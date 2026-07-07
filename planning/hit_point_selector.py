"""
planning/hit_point_selector.py
===============================
Chọn điểm đánh tối ưu từ quỹ đạo bóng.

Ưu tiên:
  1. Điểm thuộc workspace thực sự (IK thành công)
  2. Robot đến kịp (t_robot <= t_ball - margin)
  3. Gần robot nhất (x nhỏ) → nhiều thời gian chuẩn bị
"""

import numpy as np
from typing import Optional, Dict, List
from planning.workspace import WorkspaceChecker

TIME_MARGIN        = 0.02    # s  robot đến trước bóng ít nhất
MIN_TIME_TO_HIT    = 0.05    # s
NET_X_AVOID_MARGIN = 0.03    # m

# scoring weights
W_TIME_SLACK = 1.0
W_X_CLOSE    = 1.5   # ưu tiên mạnh điểm x nhỏ (gần robot)
W_Y_CENTER   = 0.4
W_HEIGHT     = 0.3
IDEAL_HIT_Z  = 0.75  # m


class HitPointSelector:
    def __init__(
        self,
        trajectory_pos,
        trajectory_vel,
        trajectory_t,
        workspace_checker: WorkspaceChecker,
        robot,
        current_joint_pos,
        net_x: float = 1.17,
    ):
        self._traj_pos  = trajectory_pos
        self._traj_vel  = trajectory_vel
        self._traj_t    = trajectory_t
        self._ws        = workspace_checker
        self._robot     = robot
        self._q_now     = np.array(current_joint_pos, dtype=np.float64)
        self._net_x     = net_x

    def select(self) -> Optional[Dict]:
        candidates = self._get_candidates()
        if not candidates:
            return None
        return self._score_and_select(candidates)

    def get_all_candidates(self) -> List[Dict]:
        return self._get_candidates()

    def update_joint_pos(self, q_now):
        self._q_now = np.array(q_now, dtype=np.float64)

    # ── filter ────────────────────────────────────────────────

    def _get_candidates(self) -> List[Dict]:
        candidates = []

        for i, (pos, vel, t_ball) in enumerate(
            zip(self._traj_pos, self._traj_vel, self._traj_t)
        ):
            # (a) quá sớm
            if t_ball < MIN_TIME_TO_HIT:
                continue

            # (b) phía đối phương → bỏ
            if pos[0] > self._net_x - NET_X_AVOID_MARGIN:
                continue

            # (c) workspace + IK check
            if not self._ws.is_valid_hit_point(pos):
                continue

            q_target = self._robot.compute_ik(pos)
            if q_target is None:
                continue

            # (d) timing
            t_robot = self._estimate_motion_time(q_target)
            if t_robot + TIME_MARGIN > t_ball:
                continue

            candidates.append({
                "position"    : pos.copy(),
                "velocity"    : vel.copy(),
                "time"        : float(t_ball),
                "time_slack"  : float(t_ball - t_robot - TIME_MARGIN),
                "joint_target": q_target,
                "traj_index"  : i,
            })

        return candidates

    # ── scoring ───────────────────────────────────────────────

    def _score_and_select(self, candidates) -> Dict:
        scores = np.array([self._score(c) for c in candidates])
        return candidates[int(np.argmax(scores))]

    def _score(self, c) -> float:
        pos   = c["position"]
        score = 0.0

        # thưởng time_slack
        score += W_TIME_SLACK * np.clip(c["time_slack"], 0.0, 2.0)

        # ưu tiên x nhỏ (gần robot) — điểm quan trọng nhất
        score -= W_X_CLOSE * (pos[0] / self._net_x)

        # gần tâm y
        score -= W_Y_CENTER * abs(pos[1])

        # chiều cao gần lý tưởng
        score -= W_HEIGHT * abs(pos[2] - IDEAL_HIT_Z)

        return float(score)

    # ── timing ────────────────────────────────────────────────

    def _estimate_motion_time(self, q_target) -> float:
        from envs.robot import JOINT_VEL_LIMITS
        delta_q     = np.abs(q_target - self._q_now)
        t_per_joint = delta_q / (JOINT_VEL_LIMITS * 0.8)
        return float(np.max(t_per_joint)) * 1.2