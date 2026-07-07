"""
agents/td3_agent.py — Twin Delayed DDPG (TD3)
================================================
Baseline algorithm để so sánh với SAC trong bài báo.

Khác biệt chính so với SAC:
  - Actor DETERMINISTIC (không có entropy/log_std)
  - Target policy smoothing: thêm nhiễu vào target action
  - Delayed policy update: chỉ update Actor mỗi `policy_freq` bước
  - Không có temperature alpha tự động
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """Deterministic policy: state → action (tanh-bounded)."""

    def __init__(self, obs_dim, action_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, action_dim)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.out(x))


class Critic(nn.Module):
    """Twin Q-network: [s,a] → (Q1, Q2)."""

    def __init__(self, obs_dim, action_dim, hidden=256):
        super().__init__()
        # Q1
        self.q1_fc1 = nn.Linear(obs_dim + action_dim, hidden)
        self.q1_fc2 = nn.Linear(hidden, hidden)
        self.q1_out = nn.Linear(hidden, 1)
        # Q2
        self.q2_fc1 = nn.Linear(obs_dim + action_dim, hidden)
        self.q2_fc2 = nn.Linear(hidden, hidden)
        self.q2_out = nn.Linear(hidden, 1)

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        q1 = F.relu(self.q1_fc1(sa)); q1 = F.relu(self.q1_fc2(q1)); q1 = self.q1_out(q1)
        q2 = F.relu(self.q2_fc1(sa)); q2 = F.relu(self.q2_fc2(q2)); q2 = self.q2_out(q2)
        return q1, q2

    def Q1(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        q1 = F.relu(self.q1_fc1(sa)); q1 = F.relu(self.q1_fc2(q1)); return self.q1_out(q1)


class TD3Agent:
    def __init__(self, obs_dim, action_dim, params, device="cpu"):
        self.device      = device
        self.action_dim  = action_dim
        self.gamma       = params.get("gamma", 0.99)
        self.tau         = params.get("tau", 0.005)
        self.policy_noise= params.get("policy_noise", 0.2)
        self.noise_clip  = params.get("noise_clip", 0.5)
        self.policy_freq = params.get("policy_freq", 2)
        self.expl_noise  = params.get("expl_noise", 0.1)

        self.actor        = Actor(obs_dim, action_dim).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_opt     = torch.optim.Adam(self.actor.parameters(),
                                              lr=params.get("actor_lr", 3e-4))

        self.critic        = Critic(obs_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_opt     = torch.optim.Adam(self.critic.parameters(),
                                               lr=params.get("critic_lr", 3e-4))

        self.total_it = 0

    def select_action(self, obs, evaluate=False):
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(s).cpu().numpy().flatten()
        if not evaluate:
            a = a + np.random.normal(0, self.expl_noise, size=self.action_dim)
        return np.clip(a, -1.0, 1.0)

    def update(self, replay_buffer, batch_size=256):
        self.total_it += 1
        s, a, r, s2, d = replay_buffer.sample(batch_size)
        s  = torch.as_tensor(s,  dtype=torch.float32, device=self.device)
        a  = torch.as_tensor(a,  dtype=torch.float32, device=self.device)
        r  = torch.as_tensor(r,  dtype=torch.float32, device=self.device).unsqueeze(-1)
        s2 = torch.as_tensor(s2, dtype=torch.float32, device=self.device)
        d  = torch.as_tensor(d,  dtype=torch.float32, device=self.device).unsqueeze(-1)

        with torch.no_grad():
            noise = (torch.randn_like(a) * self.policy_noise
                     ).clamp(-self.noise_clip, self.noise_clip)
            a2 = (self.actor_target(s2) + noise).clamp(-1.0, 1.0)
            q1_t, q2_t = self.critic_target(s2, a2)
            q_t = torch.min(q1_t, q2_t)
            y = r + (1 - d) * self.gamma * q_t

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        metrics = {"critic_loss": critic_loss.item()}

        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic.Q1(s, self.actor(s)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
            for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

            metrics["actor_loss"] = actor_loss.item()

        return metrics

    def save(self, path):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        print(f"[TD3Agent] Loaded ← {path}")