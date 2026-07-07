"""
agents/ddpg_agent.py — Deep Deterministic Policy Gradient (DDPG)
====================================================================
Baseline algorithm để so sánh với SAC trong bài báo.

Khác biệt so với TD3 (TD3 là cải tiến trực tiếp từ DDPG):
  - CHỈ 1 Critic (không có Twin Q) → dễ bị overestimation bias
  - KHÔNG có target policy smoothing (không thêm nhiễu vào target action)
  - KHÔNG có delayed policy update (Actor update MỖI bước, không trễ)

Đây là baseline "yếu nhất" trong nhóm off-policy deterministic,
thường dùng để minh họa các vấn đề mà TD3/SAC đã giải quyết.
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
    """Single Q-network: [s,a] → Q (KHÔNG có twin, khác TD3/SAC)."""

    def __init__(self, obs_dim, action_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim + action_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        q = F.relu(self.fc1(sa))
        q = F.relu(self.fc2(q))
        return self.out(q)


class DDPGAgent:
    def __init__(self, obs_dim, action_dim, params, device="cpu"):
        self.device     = device
        self.action_dim = action_dim
        self.gamma      = params.get("gamma", 0.99)
        self.tau        = params.get("tau", 0.005)
        self.expl_noise = params.get("expl_noise", 0.1)

        self.actor        = Actor(obs_dim, action_dim).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_opt     = torch.optim.Adam(self.actor.parameters(),
                                              lr=params.get("actor_lr", 1e-4))

        # CHỈ 1 Critic — khác biệt chính so với TD3 (twin Q)
        self.critic        = Critic(obs_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_opt     = torch.optim.Adam(self.critic.parameters(),
                                               lr=params.get("critic_lr", 1e-3))

    def select_action(self, obs, evaluate=False):
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(s).cpu().numpy().flatten()
        if not evaluate:
            a = a + np.random.normal(0, self.expl_noise, size=self.action_dim)
        return np.clip(a, -1.0, 1.0)

    def update(self, replay_buffer, batch_size=256):
        s, a, r, s2, d = replay_buffer.sample(batch_size)
        s  = torch.as_tensor(s,  dtype=torch.float32, device=self.device)
        a  = torch.as_tensor(a,  dtype=torch.float32, device=self.device)
        r  = torch.as_tensor(r,  dtype=torch.float32, device=self.device).unsqueeze(-1)
        s2 = torch.as_tensor(s2, dtype=torch.float32, device=self.device)
        d  = torch.as_tensor(d,  dtype=torch.float32, device=self.device).unsqueeze(-1)

        # ── Critic update (KHÔNG có target smoothing noise, khác TD3) ──
        with torch.no_grad():
            a2  = self.actor_target(s2)               # deterministic, không nhiễu
            q_t = self.critic_target(s2, a2)
            y   = r + (1 - d) * self.gamma * q_t

        q = self.critic(s, a)
        critic_loss = F.mse_loss(q, y)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ── Actor update MỖI BƯỚC (KHÔNG delayed, khác TD3) ─────────────
        actor_loss = -self.critic(s, self.actor(s)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ── Soft update target networks ─────────────────────────────────
        for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item()}

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(),
                    "critic": self.critic.state_dict()}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_target  = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        print(f"[DDPGAgent] Loaded ← {path}")