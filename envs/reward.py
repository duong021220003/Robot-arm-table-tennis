
"""
envs/reward.py — Redesigned Reward
====================================
Phần 1 [w=0.7]: Đánh trúng bóng
  Dense positioning : 1/(dist_tcp_hit + eps)  — di chuyển đến hit point
  Dense approach    : tcp_vel · ball_dir        — swing vào bóng khi gần
  Dense swing timing: thưởng khi có velocity khi ball gần
  Sparse hit        : +1.0 khi chạm bóng

Phần 2 [w=0.3]: Bóng sang bàn đối phương
  Dense direction   : ∝ vx bóng sau hit
  Sparse land       : +1.0 khi bóng nảy đúng bàn

Penalty:
  Action smooth     : -||action||²
  Joint limit       : -n_joints_near_limit
"""

import numpy as np

W_HIT  = 0.7
W_LAND = 0.3

# Phần 1 weights
W_POSITIONING  = 1.5    # khoảng cách TCP → hit point
W_APPROACH     = 2.0    # velocity TCP hướng về bóng (khi gần)
W_SWING_VEL    = 1.0    # thưởng khi có velocity trong lúc swing
HIT_SPARSE     = 1.0
DIST_EPS       = 0.05
BALL_CLOSE_DIST = 0.40  # m — bắt đầu tính approach reward khi bóng < dist này

# Phần 2 weights
W_DIRECTION    = 0.15
LAND_SPARSE    = 1.0

# Penalty
W_SMOOTH       = -0.003
W_JOINT_LIM    = -0.05

TABLE_NET_X = 1.17
TABLE_X_MAX = 2.99
TABLE_Y_MIN = -0.7625
TABLE_Y_MAX =  0.7625
TABLE_TOP_Z =  0.38
BALL_RADIUS =  0.020
BOUNCE_Z    =  TABLE_TOP_Z + BALL_RADIUS

JOINT_POS_LIMITS = np.array([
    [-np.pi,    np.pi   ],
    [-1.91986,  1.91986 ],
    [-3.05433,  1.309   ],
    [-np.pi,    np.pi   ],
    [-2.18166,  2.0944  ],
    [-2*np.pi,  2*np.pi ],
], dtype=np.float32)


class RewardFunction:
    def __init__(self, hit_point, net_x=TABLE_NET_X, swing_time=0.35):
        self._hit_point  = np.array(hit_point, dtype=np.float32)
        self._net_x      = net_x
        self._swing_time = swing_time
        self._hit_done   = False
        self._land_done  = False

    def compute(
        self,
        joint_pos, joint_vel,
        tcp_pos, tcp_vel,
        ball_pos, ball_vel,
        hit_occurred, time_to_hit, action,
    ) -> float:
        r  = W_HIT  * self._hit_reward(tcp_pos, tcp_vel, ball_pos,
                                        ball_vel, hit_occurred, time_to_hit)
        r += W_LAND * self._land_reward(ball_pos, ball_vel)
        r += self._smooth_penalty(action)
        r += self._joint_limit_penalty(joint_pos)
        return float(r)

    def reset(self, hit_point):
        self._hit_point = np.array(hit_point, dtype=np.float32)
        self._hit_done  = False
        self._land_done = False

    # ── Phần 1: Hit ───────────────────────────────────────────

    def _hit_reward(self, tcp_pos, tcp_vel, ball_pos, ball_vel,
                    hit_occurred, time_to_hit):
        r = 0.0

        # 1a. Positioning: khoảng cách TCP → hit_point
        dist_to_hit = float(np.linalg.norm(tcp_pos - self._hit_point))
        r += W_POSITIONING / (dist_to_hit + DIST_EPS)

        # 1b. Approach reward: khi bóng gần, thưởng TCP đang đi về phía bóng
        dist_to_ball = float(np.linalg.norm(tcp_pos - ball_pos))
        if dist_to_ball < BALL_CLOSE_DIST:
            # hướng từ tcp đến bóng
            to_ball = (ball_pos - tcp_pos) / (dist_to_ball + 1e-6)
            # tcp velocity component hướng về bóng
            approach_speed = float(np.dot(tcp_vel, to_ball))
            r += W_APPROACH * np.clip(approach_speed, 0.0, 5.0) / 5.0

        # 1c. Swing velocity reward: thưởng khi đang swing (time_to_hit nhỏ)
        # và tcp có velocity cao
        if time_to_hit < self._swing_time:
            tcp_speed = float(np.linalg.norm(tcp_vel))
            r += W_SWING_VEL * np.clip(tcp_speed, 0.0, 2.0) / 2.0

        # 1d. Sparse hit bonus
        if hit_occurred and not self._hit_done:
            r += HIT_SPARSE
            self._hit_done = True

        return r

    # ── Phần 2: Land ──────────────────────────────────────────

    def _land_reward(self, ball_pos, ball_vel):
        if not self._hit_done:
            return 0.0
        r = 0.0

        # dense: bóng đang bay về phía đối phương
        vx = float(np.clip(ball_vel[0], 0.0, 15.0))
        r += W_DIRECTION * vx / 15.0

        # sparse: bóng nảy đúng bàn đối phương
        if not self._land_done and self._is_opponent_bounce(ball_pos, ball_vel):
            r += LAND_SPARSE
            self._land_done = True

        return r

    def _is_opponent_bounce(self, ball_pos, ball_vel):
        on_z  = abs(ball_pos[2] - BOUNCE_Z) < 0.05
        going_down = ball_vel[2] < 0
        on_x  = self._net_x < ball_pos[0] <= TABLE_X_MAX
        on_y  = TABLE_Y_MIN <= ball_pos[1] <= TABLE_Y_MAX
        return bool(on_z and going_down and on_x and on_y)

    # ── Penalty ───────────────────────────────────────────────

    def _smooth_penalty(self, action):
        return W_SMOOTH * float(np.dot(action, action))

    def _joint_limit_penalty(self, joint_pos):
        ranges    = JOINT_POS_LIMITS[:,1] - JOINT_POS_LIMITS[:,0]
        margin    = 0.05 * ranges
        dist_low  = joint_pos - JOINT_POS_LIMITS[:,0]
        dist_high = JOINT_POS_LIMITS[:,1] - joint_pos
        too_close = np.minimum(dist_low, dist_high) < margin
        return W_JOINT_LIM * float(np.sum(too_close))

    def breakdown(self, joint_pos, joint_vel, tcp_pos, tcp_vel,
                  ball_pos, ball_vel, hit_occurred, time_to_hit, action):
        hr = self._hit_reward(tcp_pos, tcp_vel, ball_pos, ball_vel,
                               hit_occurred, time_to_hit)
        lr = self._land_reward(ball_pos, ball_vel)
        sp = self._smooth_penalty(action)
        jp = self._joint_limit_penalty(joint_pos)
        return {
            "hit_reward":  W_HIT * hr,
            "land_reward": W_LAND * lr,
            "smooth_pen":  sp,
            "jlim_pen":    jp,
            "total":       W_HIT*hr + W_LAND*lr + sp + jp,
            "hit_done":    self._hit_done,
            "land_done":   self._land_done,
        }