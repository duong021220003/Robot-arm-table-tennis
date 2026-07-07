


"""
planning/trajectory.py — RK4 với Drag + Magnus
===============================================
Hằng số PHẢI khớp với ball.py:
  BALL_MASS     = 0.0027
  BALL_RADIUS   = 0.020
  AIR_DENSITY   = 1.204
  DRAG_COEFF    = 0.47
  MAGNUS_COEFF  = 0.60
  RESTITUTION   = 0.55
  FRICTION_XY   = 0.40
"""

import numpy as np
from typing import Tuple, Optional

# ── hằng số khớp ball.py ──────────────────────────────────────
BALL_MASS     = 0.0027
BALL_RADIUS   = 0.020
BALL_AREA     = np.pi * BALL_RADIUS ** 2
AIR_DENSITY   = 1.204
DRAG_COEFF    = 0.47
MAGNUS_COEFF  = 0.60

GRAVITY       = np.array([0.0, 0.0, -9.81])
TABLE_TOP_Z   = 0.38
BOUNCE_Z      = TABLE_TOP_Z + BALL_RADIUS   # = 0.40
RESTITUTION   = 0.55
FRICTION_XY   = 0.40
MAX_BOUNCES   = 5

# spin mặc định (topspin nhẹ, khớp ball.py default)
DEFAULT_SPIN  = np.array([0., -20., 0.])


class BallTrajectory:
    """
    Tích phân quỹ đạo bóng bằng RK4 với đầy đủ vật lý:
      gravity + drag + Magnus

    Parameters
    ----------
    dt     : bước tích phân [s]
    bounce : mô phỏng nảy bàn
    """

    def __init__(self, dt: float = 0.005, bounce: bool = True, **kwargs):
        self.dt     = dt
        self.bounce = bounce

    def predict(
        self,
        pos0,
        vel0,
        t_max: float = 3.0,
        spin=None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns: (traj_pos, traj_vel, traj_t)
        spin: angular velocity [rad/s], mặc định DEFAULT_SPIN
        """
        omega = np.array(spin, dtype=np.float64) \
                if spin is not None else DEFAULT_SPIN.copy()

        state = np.concatenate([
            np.array(pos0, dtype=np.float64),
            np.array(vel0, dtype=np.float64),
        ])

        n_max      = int(t_max / self.dt) + 2
        positions  = np.empty((n_max, 3), dtype=np.float64)
        velocities = np.empty((n_max, 3), dtype=np.float64)
        times      = np.empty(n_max,       dtype=np.float64)

        n_bounces = 0
        count     = 0

        for i in range(n_max):
            positions [count] = state[:3]
            velocities[count] = state[3:]
            times     [count] = i * self.dt
            count += 1

            prev  = state.copy()
            state = self._rk4(state, omega)

            # bounce
            if (self.bounce
                    and state[2] <= BOUNCE_Z
                    and state[5] < 0
                    and n_bounces < MAX_BOUNCES):
                state     = self._interp_bounce(prev, state)
                state     = self._apply_bounce(state)
                # spin giảm sau nảy
                omega    *= 0.70
                n_bounces += 1

            if state[2] < TABLE_TOP_Z - 0.30: break
            if abs(state[0]) > 6.0 or abs(state[1]) > 3.0: break

        return (
            positions [:count].astype(np.float32),
            velocities[:count].astype(np.float32),
            times     [:count].astype(np.float32),
        )

    # ── RK4 ──────────────────────────────────────────────────

    def _rk4(self, s, omega):
        dt = self.dt
        k1 = self._deriv(s,          omega)
        k2 = self._deriv(s + dt/2*k1, omega)
        k3 = self._deriv(s + dt/2*k2, omega)
        k4 = self._deriv(s + dt  *k3, omega)
        return s + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    def _deriv(self, s, omega):
        """
        ds/dt = [v, a]
        a = gravity + drag/m + magnus/m
        """
        vel   = s[3:]
        speed = np.linalg.norm(vel)
        a     = GRAVITY.copy()

        if speed > 1e-6:
            # drag
            a += (-0.5 * AIR_DENSITY * DRAG_COEFF * BALL_AREA
                  / BALL_MASS * speed * vel)
            # Magnus
            a += (0.5 * AIR_DENSITY * MAGNUS_COEFF * BALL_AREA
                  * BALL_RADIUS / BALL_MASS * np.cross(omega, vel))

        return np.concatenate([vel, a])

    # ── bounce ────────────────────────────────────────────────

    def _interp_bounce(self, s0, s1):
        alpha = np.clip((BOUNCE_Z - s0[2]) / (s1[2] - s0[2] + 1e-12),
                        0.0, 1.0)
        return s0 + alpha * (s1 - s0)

    def _apply_bounce(self, s):
        s    = s.copy()
        s[2] = BOUNCE_Z + 1e-4
        s[5] = -RESTITUTION * s[5]
        s[3] *= (1.0 - FRICTION_XY)
        s[4] *= (1.0 - FRICTION_XY)
        return s

    # ── utilities ─────────────────────────────────────────────

    @staticmethod
    def find_bounce_point(traj_pos, traj_t, table_z=BOUNCE_Z):
        for i in range(len(traj_pos) - 1):
            z0, z1 = traj_pos[i,2], traj_pos[i+1,2]
            if z0 >= table_z >= z1:
                a   = (table_z - z0) / (z1 - z0 + 1e-12)
                pos = traj_pos[i] + a*(traj_pos[i+1] - traj_pos[i])
                t   = traj_t[i]   + a*(traj_t[i+1]   - traj_t[i])
                return pos, float(t)
        return None

    @staticmethod
    def find_table_crossing(traj_pos, traj_t, x_net=1.17):
        for i in range(len(traj_pos) - 1):
            x0, x1 = traj_pos[i,0], traj_pos[i+1,0]
            if (x0 - x_net)*(x1 - x_net) <= 0:
                a   = (x_net - x0)/(x1 - x0 + 1e-12)
                pos = traj_pos[i] + a*(traj_pos[i+1] - traj_pos[i])
                t   = traj_t[i]   + a*(traj_t[i+1]   - traj_t[i])
                return pos, float(t)
        return None





