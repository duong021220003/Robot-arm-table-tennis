"""
agents/actor.py
===============
Gaussian Actor với tanh squashing cho SAC.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class Actor(nn.Module):
    def __init__(
        self,
        state_dim:   int,
        action_dim:  int,
        hidden_dim:  int = 256,
        log_std_min: float = -20.0,
        log_std_max: float =   2.0,
    ):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.mu_head      = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # output layer nhỏ → action ban đầu gần 0
        for layer in [self.mu_head, self.log_std_head]:
            nn.init.xavier_uniform_(layer.weight, gain=0.01)
            nn.init.constant_(layer.bias, 0.0)

    # ──────────────────────────────────────────────────────────────

    def forward(self, state: torch.Tensor):
        x       = self.net(state)
        mu      = self.mu_head(x)
        log_std = self.log_std_head(x).clamp(self.log_std_min, self.log_std_max)
        return mu, log_std

    def sample(self, state: torch.Tensor):
        """
        Sample action + log_prob dùng khi train.

        Dùng log-sum-exp trick thay cho log(1 - tanh²(x) + ε)
        → ổn định số học hơn ở vùng |action| ≈ 1.

        Returns
        -------
        action   : (B, action_dim)  ∈ [-1, 1]
        log_prob : (B, 1)
        """
        mu, log_std = self.forward(state)
        std    = log_std.exp()
        dist   = Normal(mu, std)

        x_t    = dist.rsample()                   # reparameterization
        action = torch.tanh(x_t)

        # log_prob với tanh correction (log-sum-exp trick)
        log_prob = dist.log_prob(x_t)
        log_prob -= 2.0 * (np.log(2.0) - x_t - F.softplus(-2.0 * x_t))
        log_prob  = log_prob.sum(dim=1, keepdim=True)

        return action, log_prob

    def deterministic(self, state: torch.Tensor) -> torch.Tensor:
        """Dùng khi evaluate — không noise."""
        mu, _ = self.forward(state)
        return torch.tanh(mu)