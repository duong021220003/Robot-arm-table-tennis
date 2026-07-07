"""
agents/replay_buffer.py
=======================
Replay buffer với Welford online normalisation cho observation.
"""

import numpy as np
import torch


class ReplayBuffer:
    """
    Ring-buffer experience replay.

    Parameters
    ----------
    state_dim     : int
    action_dim    : int
    capacity      : int    kích thước buffer
    normalize_obs : bool   bật Welford online mean/var normalisation
    """

    def __init__(
        self,
        state_dim:    int,
        action_dim:   int,
        capacity:     int  = 1_000_000,
        normalize_obs: bool = False,
    ):
        self.capacity      = capacity
        self.state_dim     = state_dim
        self.normalize_obs = normalize_obs
        self._ptr          = 0
        self._size         = 0

        # ── storage ───────────────────────────────────────────────
        self._s  = np.zeros((capacity, state_dim),  dtype=np.float32)
        self._a  = np.zeros((capacity, action_dim), dtype=np.float32)
        self._r  = np.zeros((capacity, 1),          dtype=np.float32)
        self._ns = np.zeros((capacity, state_dim),  dtype=np.float32)
        self._d  = np.zeros((capacity, 1),          dtype=np.float32)

        # ── Welford stats (online) ────────────────────────────────
        if normalize_obs:
            self._obs_mean  = np.zeros(state_dim, dtype=np.float64)
            self._obs_M2    = np.ones(state_dim,  dtype=np.float64)  # sum of sq diffs
            self._obs_count = 0

    # ──────────────────────────────────────────────────────────────

    def add(
        self,
        state,
        action,
        reward: float,
        next_state,
        done: bool,
    ):
        if self.normalize_obs:
            self._welford_update(np.asarray(state, dtype=np.float64))

        self._s [self._ptr] = state
        self._a [self._ptr] = action
        self._r [self._ptr] = reward
        self._ns[self._ptr] = next_state
        self._d [self._ptr] = float(done)

        self._ptr  = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int):
        """
        Returns
        -------
        5-tuple of FloatTensors: (state, action, reward, next_state, done)
        State/next_state are normalised if normalize_obs=True.
        """
        idx = np.random.randint(0, self._size, size=batch_size)

        s  = self._s [idx].copy()
        ns = self._ns[idx].copy()

        if self.normalize_obs:
            s  = self._normalize(s)
            ns = self._normalize(ns)

        return (
            torch.FloatTensor(s),
            torch.FloatTensor(self._a[idx]),
            torch.FloatTensor(self._r[idx]),
            torch.FloatTensor(ns),
            torch.FloatTensor(self._d[idx]),
        )

    def is_ready(self, batch_size: int) -> bool:
        """Buffer có đủ samples để train chưa."""
        return self._size >= batch_size

    def __len__(self) -> int:
        return self._size

    # ── Welford online mean / variance ────────────────────────────

    def _welford_update(self, obs: np.ndarray):
        """Cập nhật running mean và M2 (sum of squared deviations)."""
        self._obs_count += 1
        delta             = obs - self._obs_mean
        self._obs_mean   += delta / self._obs_count
        delta2            = obs - self._obs_mean
        self._obs_M2     += delta * delta2

    def _normalize(self, obs: np.ndarray) -> np.ndarray:
        if self._obs_count < 2:
            return obs
        var = self._obs_M2 / (self._obs_count - 1)
        return ((obs - self._obs_mean) / (np.sqrt(var) + 1e-8)).astype(np.float32)

    # ── checkpoint (dùng khi save/load training state) ────────────

    def get_norm_stats(self):
        """Trả về dict stats để lưu vào checkpoint."""
        if not self.normalize_obs:
            return {}
        return {
            "obs_mean":  self._obs_mean.copy(),
            "obs_M2":    self._obs_M2.copy(),
            "obs_count": self._obs_count,
        }

    def load_norm_stats(self, stats: dict):
        if not self.normalize_obs or not stats:
            return
        self._obs_mean  = stats["obs_mean"]
        self._obs_M2    = stats["obs_M2"]
        self._obs_count = stats["obs_count"]