"""
agents/critic.py
================
Twin Q-network (Clipped Double Q) cho SAC.
"""

import torch
import torch.nn as nn


def _build_mlp(in_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, 1),
    )


class Critic(nn.Module):
    def __init__(
        self,
        state_dim:  int,
        action_dim: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        in_dim   = state_dim + action_dim
        self.q1  = _build_mlp(in_dim, hidden_dim)
        self.q2  = _build_mlp(in_dim, hidden_dim)

        # output layer nhỏ → Q-value ổn định ban đầu
        for net in [self.q1, self.q2]:
            nn.init.xavier_uniform_(net[-1].weight, gain=0.01)
            nn.init.constant_(net[-1].bias, 0.0)

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ):
        """Returns (q1, q2) — shape (B, 1) each."""
        sa = torch.cat([state, action], dim=1)
        return self.q1(sa), self.q2(sa)

    def q_min(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """min(Q1, Q2) — dùng cho actor update."""
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)