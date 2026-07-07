"""
envs/robot.py
=============
Wrapper for the 6-DOF table-tennis robot arm in PyBullet.

Handles:
  • URDF loading & joint indexing
  • Joint state read / write
  • Velocity control (SAC action interface)
  • Analytical + PyBullet IK
  • TCP (tool-centre-point) position query
  • Joint limit enforcement
"""

import numpy as np
import pybullet as p
from typing import Optional, Tuple, List

# ── joint specs (from URDF) ───────────────────────────────────────────────────
NUM_JOINTS = 6

JOINT_POS_LIMITS = np.array([
    [-np.pi,    np.pi   ],   # joint_1  base rotation
    [-1.91986,  1.91986 ],   # joint_2  shoulder pitch
    [-3.05433,  1.309   ],   # joint_3  elbow pitch
    [-np.pi,    np.pi   ],   # joint_4  wrist roll
    [-2.18166,  2.0944  ],   # joint_5  wrist pitch
    [-2*np.pi,  2*np.pi ],   # joint_6  wrist yaw
], dtype=np.float64)

JOINT_VEL_LIMITS = np.array([4.36, 4.36, 4.36, 5.58, 5.58, 7.33],
                              dtype=np.float64)
JOINT_EFFORT_LIMITS = np.array([100., 100., 50., 25., 25., 15.],
                                dtype=np.float64)

# link names used for IK
TCP_LINK_NAME = "tcp"


class Robot:
    """
    6-DOF robot arm controlled via joint velocity.

    Parameters
    ----------
    urdf_path : str
        Path to robot.urdf.
    physics_client : int
        PyBullet client ID.
    home_pose : array-like (6,)
        Default joint configuration [rad].
    base_pos : array-like (3,)
        World position of the robot base.
    base_orn : array-like (4,)
        Base orientation as quaternion [x,y,z,w].
    """

    def __init__(
        self,
        urdf_path: str,
        physics_client: int,
        home_pose,
        base_pos=(0.0, 0.0, 0.0),
        base_orn=(0.0, 0.0, 0.0, 1.0),
    ):
        self._client   = physics_client
        self._home     = np.array(home_pose, dtype=np.float64)
        self._base_pos = list(base_pos)
        self._base_orn = list(base_orn)

        self._id            = self._load_urdf(urdf_path)
        self._joint_indices = self._find_revolute_joints()
        self._tcp_index     = self._find_link_index(TCP_LINK_NAME)

        # initialise at home pose
        self._reset_to_home()

    # ══════════════════════════════════════════════════════════════════════════
    # URDF loading & introspection
    # ══════════════════════════════════════════════════════════════════════════

    def _load_urdf(self, path: str) -> int:
        robot_id = p.loadURDF(
            path,
            basePosition=self._base_pos,
            baseOrientation=self._base_orn,
            useFixedBase=True,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=self._client,
        )
        return robot_id

    def _find_revolute_joints(self) -> List[int]:
        """Return PyBullet joint indices for the 6 revolute joints (in order)."""
        revolute = []
        n = p.getNumJoints(self._id, physicsClientId=self._client)
        for i in range(n):
            info = p.getJointInfo(self._id, i, physicsClientId=self._client)
            if info[2] == p.JOINT_REVOLUTE:          # joint type
                revolute.append(i)
        assert len(revolute) == NUM_JOINTS, (
            f"Expected {NUM_JOINTS} revolute joints, found {len(revolute)}"
        )
        return revolute

    def _find_link_index(self, name: str) -> int:
        """Return PyBullet link index by link name."""
        n = p.getNumJoints(self._id, physicsClientId=self._client)
        for i in range(n):
            info = p.getJointInfo(self._id, i, physicsClientId=self._client)
            if info[12].decode() == name:            # link name field
                return i
        raise ValueError(f"Link '{name}' not found in URDF.")

    # ══════════════════════════════════════════════════════════════════════════
    # Initialisation
    # ══════════════════════════════════════════════════════════════════════════

    def _reset_to_home(self):
        for idx, joint_idx in enumerate(self._joint_indices):
            p.resetJointState(
                self._id, joint_idx,
                targetValue=self._home[idx],
                targetVelocity=0.0,
                physicsClientId=self._client,
            )
        # disable default motors so velocity control works cleanly
        p.setJointMotorControlArray(
            self._id,
            self._joint_indices,
            p.VELOCITY_CONTROL,
            targetVelocities=[0.0] * NUM_JOINTS,
            forces=[0.0] * NUM_JOINTS,
            physicsClientId=self._client,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # State access
    # ══════════════════════════════════════════════════════════════════════════

    def get_joint_states(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        pos : np.ndarray (6,)  joint positions  [rad]
        vel : np.ndarray (6,)  joint velocities [rad/s]
        """
        states = p.getJointStates(
            self._id, self._joint_indices, physicsClientId=self._client
        )
        pos = np.array([s[0] for s in states], dtype=np.float32)
        vel = np.array([s[1] for s in states], dtype=np.float32)
        return pos, vel

    def get_tcp_position(self) -> np.ndarray:
        """Return world position of the TCP link [m]."""
        state = p.getLinkState(
            self._id, self._tcp_index,
            computeForwardKinematics=True,
            physicsClientId=self._client,
        )
        return np.array(state[4], dtype=np.float32)  # worldLinkFramePosition

    def get_tcp_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (position [3], quaternion [4]) of TCP in world frame."""
        state = p.getLinkState(
            self._id, self._tcp_index,
            computeForwardKinematics=True,
            physicsClientId=self._client,
        )
        pos = np.array(state[4], dtype=np.float32)
        orn = np.array(state[5], dtype=np.float32)
        return pos, orn

    # ══════════════════════════════════════════════════════════════════════════
    # Control
    # ══════════════════════════════════════════════════════════════════════════

    def set_joint_velocities(self, velocities):
        """
        Apply joint velocity commands (SAC action interface).

        Parameters
        ----------
        velocities : array-like (6,)  [rad/s], clipped to JOINT_VEL_LIMITS.
        """
        velocities = np.clip(
            np.array(velocities, dtype=np.float64),
            -JOINT_VEL_LIMITS, JOINT_VEL_LIMITS,
        )
        p.setJointMotorControlArray(
            self._id,
            self._joint_indices,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocities=velocities.tolist(),
            forces=JOINT_EFFORT_LIMITS.tolist(),
            physicsClientId=self._client,
        )

    def set_joint_positions(self, positions, max_vel=None):
        """
        Move joints to target positions (position control, used in IK warm-start).

        Parameters
        ----------
        positions : array-like (6,)   [rad]
        max_vel   : array-like (6,) | None   max speed per joint [rad/s]
        """
        positions = np.clip(
            np.array(positions, dtype=np.float64),
            JOINT_POS_LIMITS[:, 0], JOINT_POS_LIMITS[:, 1],
        )
        if max_vel is None:
            max_vel = (JOINT_VEL_LIMITS * 0.5).tolist()
        p.setJointMotorControlArray(
            self._id,
            self._joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=positions.tolist(),
            targetVelocities=[0.0] * NUM_JOINTS,
            forces=JOINT_EFFORT_LIMITS.tolist(),
            physicsClientId=self._client,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Inverse Kinematics
    # ══════════════════════════════════════════════════════════════════════════

    def compute_ik(
        self,
        target_pos,
        target_orn=None,
        max_iters: int = 200,
        tol: float = 1e-3,
    ) -> Optional[np.ndarray]:
        """
        Compute joint angles to place TCP at target_pos (optionally target_orn).

        Uses PyBullet's damped-least-squares IK with joint limits.

        Parameters
        ----------
        target_pos : array-like (3,)    desired TCP world position [m]
        target_orn : array-like (4,) | None  desired quaternion [x,y,z,w]
        max_iters  : int                IK solver iterations
        tol        : float              position tolerance [m]

        Returns
        -------
        joint_angles : np.ndarray (6,) or None if IK failed / out of workspace
        """
        target_pos = list(target_pos)

        lower  = JOINT_POS_LIMITS[:, 0].tolist()
        upper  = JOINT_POS_LIMITS[:, 1].tolist()
        ranges = (JOINT_POS_LIMITS[:, 1] - JOINT_POS_LIMITS[:, 0]).tolist()
        rest   = self._home.tolist()
        kwargs = dict(
            bodyUniqueId=self._id,
            endEffectorLinkIndex=self._tcp_index,
            targetPosition=target_pos,
            lowerLimits=lower,
            upperLimits=upper,
            jointRanges=ranges,
            restPoses=rest,
            physicsClientId=self._client,
        )
        if target_orn is not None:
            kwargs["targetOrientation"] = list(target_orn)

        ik_sol = p.calculateInverseKinematics(**kwargs)

        # extract only the 6 revolute joints
        joint_sol = np.array(ik_sol[:NUM_JOINTS], dtype=np.float32)

        # verify with FK
        achieved = self._fk_from_ik(joint_sol)
        err = np.linalg.norm(achieved - np.array(target_pos))
        if err > 5 * tol:
            return None           # IK failed to converge
        return joint_sol

    def _fk_from_ik(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Quick FK: temporarily reset joints, read TCP, restore.
        Used only inside compute_ik to validate the solution.
        """
        current_pos, current_vel = self.get_joint_states()

        for idx, jidx in enumerate(self._joint_indices):
            p.resetJointState(self._id, jidx,
                              targetValue=float(joint_angles[idx]),
                              targetVelocity=0.0,
                              physicsClientId=self._client)

        tcp = self.get_tcp_position()

        # restore
        for idx, jidx in enumerate(self._joint_indices):
            p.resetJointState(self._id, jidx,
                              targetValue=float(current_pos[idx]),
                              targetVelocity=float(current_vel[idx]),
                              physicsClientId=self._client)
        return tcp

    # ══════════════════════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════════════════════

    def reset(self):
        """Reset robot to home pose with zero velocity."""
        self._reset_to_home()

    @property
    def body_id(self) -> int:
        return self._id

    @property
    def joint_indices(self) -> List[int]:
        return self._joint_indices

    @property
    def tcp_link_index(self) -> int:
        return self._tcp_index

    def check_joint_limits(self, positions) -> bool:
        """Return True if all joint positions are within limits."""
        positions = np.array(positions)
        return bool(
            np.all(positions >= JOINT_POS_LIMITS[:, 0]) and
            np.all(positions <= JOINT_POS_LIMITS[:, 1])
        )