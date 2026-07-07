
import numpy as np
import pybullet as p

BALL_MASS         = 0.0027
BALL_RADIUS       = 0.020
BALL_AREA         = np.pi * BALL_RADIUS ** 2
AIR_DENSITY       = 1.204
DRAG_COEFF        = 0.47
MAGNUS_COEFF      = 0.60
BALL_RESTITUTION  = 0.55
BALL_LAT_FRICTION = 0.40


class Ball:
    def __init__(
        self,
        physics_client: int,
        init_pos,
        init_vel,
        spin=None,
    ):
        self._client   = physics_client
        self._init_pos = np.array(init_pos, dtype=np.float64)
        self._init_vel = np.array(init_vel, dtype=np.float64)
        # topspin mặc định nhẹ, có thể override
        self._spin     = np.array(spin if spin is not None
                                  else [0., -20., 0.], dtype=np.float64)
        self._id       = self._create()

    # ── tạo bóng ─────────────────────────────────────────────

    def _create(self) -> int:
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=BALL_RADIUS,
                                     physicsClientId=self._client)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=BALL_RADIUS,
                                  rgbaColor=[0.95, 0.95, 0.95, 1.0],
                                  physicsClientId=self._client)
        body = p.createMultiBody(
            baseMass=BALL_MASS,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=self._init_pos.tolist(),
            physicsClientId=self._client,
        )
        p.changeDynamics(
            body, -1,
            restitution=BALL_RESTITUTION,
            lateralFriction=BALL_LAT_FRICTION,
            rollingFriction=0.001,
            linearDamping=0.0,    # aerodynamics tự xử lý
            angularDamping=0.05,
            physicsClientId=self._client,
        )
        p.resetBaseVelocity(
            body,
            linearVelocity=self._init_vel.tolist(),
            angularVelocity=self._spin.tolist(),
            physicsClientId=self._client,
        )
        return body

    # ── state ─────────────────────────────────────────────────

    def get_state(self):
        pos, _ = p.getBasePositionAndOrientation(self._id,
                                                  physicsClientId=self._client)
        vel, _ = p.getBaseVelocity(self._id, physicsClientId=self._client)
        return np.array(pos, dtype=np.float32), np.array(vel, dtype=np.float32)

    def get_spin(self) -> np.ndarray:
        _, ang = p.getBaseVelocity(self._id, physicsClientId=self._client)
        return np.array(ang, dtype=np.float32)

    @property
    def body_id(self) -> int:
        return self._id

    # ── aerodynamics — gọi MỖI substep ───────────────────────

    def apply_aerodynamics(self):
        """
        Apply drag + Magnus force mỗi simulation step.

        F_drag   = -0.5 × ρ × Cd × A × |v| × v
        F_magnus =  0.5 × ρ × Cl × A × r × (ω × v)

        Gọi trước p.stepSimulation() mỗi substep.
        """
        pos, _ = p.getBasePositionAndOrientation(self._id,
                                                  physicsClientId=self._client)
        vel, ang = p.getBaseVelocity(self._id, physicsClientId=self._client)
        vel  = np.array(vel,  dtype=np.float64)
        spin = np.array(ang,  dtype=np.float64)
        speed = np.linalg.norm(vel)

        if speed < 1e-6:
            return

        # drag
        f_drag = (-0.5 * AIR_DENSITY * DRAG_COEFF * BALL_AREA
                  * speed * vel)

        # Magnus
        f_magnus = (0.5 * AIR_DENSITY * MAGNUS_COEFF * BALL_AREA
                    * BALL_RADIUS * np.cross(spin, vel))

        f_total = f_drag + f_magnus
        p.applyExternalForce(
            self._id, -1,
            forceObj=f_total.tolist(),
            posObj=list(pos),
            flags=p.WORLD_FRAME,
            physicsClientId=self._client,
        )

    # ── reset ─────────────────────────────────────────────────

    def reset(self, pos=None, vel=None, spin=None):
        pos  = np.array(pos  if pos  is not None else self._init_pos)
        vel  = np.array(vel  if vel  is not None else self._init_vel)
        spin = np.array(spin if spin is not None else self._spin)
        p.resetBasePositionAndOrientation(self._id, pos.tolist(), [0,0,0,1],
                                          physicsClientId=self._client)
        p.resetBaseVelocity(self._id,
                            linearVelocity=vel.tolist(),
                            angularVelocity=spin.tolist(),
                            physicsClientId=self._client)