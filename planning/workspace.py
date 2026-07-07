"""
planning/workspace.py — HIT_Z_MIN thấp hơn để bắt điểm sau nảy
"""
import numpy as np
from typing import Optional

REACH_MIN = np.array([-0.20, -1.10, 0.30], dtype=np.float32)
REACH_MAX = np.array([ 1.10,  1.10, 1.60], dtype=np.float32)

HIT_Z_MIN = 0.42   # ngay trên BOUNCE_Z (0.40), chấp nhận điểm thấp
HIT_Z_MAX = 1.60


class WorkspaceChecker:
    def __init__(self, robot, build_voxel_map=False,
                 voxel_resolution=0.04, ik_tol=0.01):
        self._robot  = robot
        self._ik_tol = ik_tol
        self._voxels = None
        if build_voxel_map:
            self._voxels = self._build_voxel_map(voxel_resolution)

    def is_reachable(self, pos) -> bool:
        pos = np.array(pos, dtype=np.float32)
        if not self._in_aabb(pos):
            return False
        if self._voxels is not None:
            return self._in_voxels(pos)
        return self._robot.compute_ik(pos, tol=self._ik_tol) is not None

    def is_valid_hit_point(self, pos) -> bool:
        pos = np.array(pos, dtype=np.float32)
        if not (HIT_Z_MIN <= pos[2] <= HIT_Z_MAX):
            return False
        return self.is_reachable(pos)

    def filter_trajectory(self, traj_pos, traj_vel, traj_t, strict=True):
        check = self.is_valid_hit_point if strict else self.is_reachable
        mask  = np.array([check(p) for p in traj_pos], dtype=bool)
        return traj_pos[mask], traj_vel[mask], traj_t[mask]

    def _in_aabb(self, pos):
        return bool(np.all(pos >= REACH_MIN) and np.all(pos <= REACH_MAX))

    def _build_voxel_map(self, res):
        from envs.robot import JOINT_POS_LIMITS
        print("[WorkspaceChecker] Building voxel map ...")
        n = 5; vx = set()
        ranges = [np.linspace(lo, hi, n) for lo, hi in JOINT_POS_LIMITS]
        for j1 in ranges[0]:
          for j2 in ranges[1]:
            for j3 in ranges[2]:
              for j4 in ranges[3]:
                for j5 in ranges[4]:
                  for j6 in ranges[5]:
                    tcp = self._robot._fk_from_ik(
                        np.array([j1,j2,j3,j4,j5,j6]))
                    vx.add(self._key(tcp, res))
        print(f"[WorkspaceChecker] {len(vx)} voxels.")
        return {"voxels": vx, "res": res}

    def _key(self, pos, res):
        return tuple((pos / res).astype(int))

    def _in_voxels(self, pos):
        res = self._voxels["res"]; key = self._key(pos, res)
        for dx in (-1,0,1):
          for dy in (-1,0,1):
            for dz in (-1,0,1):
              if (key[0]+dx,key[1]+dy,key[2]+dz) in self._voxels["voxels"]:
                return True
        return False