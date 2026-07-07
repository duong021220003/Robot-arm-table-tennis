"""
agents/ppo_agent.py — Proximal Policy Optimization (PPO)
============================================================
Baseline algorithm để so sánh với SAC trong bài báo.

Khác biệt chính so với SAC:
  - ON-POLICY: thu thập rollout đầy đủ trước khi update (không có ReplayBuffer)
  - Clipped surrogate objective thay vì entropy-regularized objective
  - GAE (Generalized Advantage Estimation) để tính advantage
  - Update nhiều epoch trên cùng 1 batch rollout (data reuse hạn chế)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden=256):
        super().__init__()
        # Actor (Gaussian policy)
        self.a_fc1 = nn.Linear(obs_dim, hidden)
        self.a_fc2 = nn.Linear(hidden, hidden)
        self.mu    = nn.Linear(hidden, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim) - 0.5)

        # Critic (state-value V(s))
        self.c_fc1 = nn.Linear(obs_dim, hidden)
        self.c_fc2 = nn.Linear(hidden, hidden)
        self.v_out = nn.Linear(hidden, 1)

    def actor_forward(self, s):
        x = F.relu(self.a_fc1(s))
        x = F.relu(self.a_fc2(x))
        mu = torch.tanh(self.mu(x))
        std = self.log_std.exp().expand_as(mu)
        return mu, std

    def critic_forward(self, s):
        x = F.relu(self.c_fc1(s))
        x = F.relu(self.c_fc2(x))
        return self.v_out(x)

    def get_action(self, s, deterministic=False):
        mu, std = self.actor_forward(s)
        if deterministic:
            return mu, None, None
        dist = Normal(mu, std)
        a = dist.rsample()
        a_clipped = torch.clamp(a, -1.0, 1.0)
        logp = dist.log_prob(a).sum(-1)
        return a_clipped, logp, dist

    def evaluate_action(self, s, a):
        mu, std = self.actor_forward(s)
        dist = Normal(mu, std)
        logp = dist.log_prob(a).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic_forward(s).squeeze(-1)
        return logp, entropy, value


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.states, self.actions, self.rewards = [], [], []
        self.dones, self.logps, self.values = [], [], []

    def add(self, s, a, r, d, logp, v):
        self.states.append(s); self.actions.append(a)
        self.rewards.append(r); self.dones.append(d)
        self.logps.append(logp); self.values.append(v)

    def __len__(self):
        return len(self.states)


class PPOAgent:
    def __init__(self, obs_dim, action_dim, params, device="cpu"):
        self.device     = device
        self.gamma      = params.get("gamma", 0.99)
        self.gae_lambda = params.get("gae_lambda", 0.95)
        self.clip_eps   = params.get("clip_eps", 0.2)
        self.epochs     = params.get("epochs", 10)
        self.batch_size = params.get("batch_size", 64)
        self.vf_coef    = params.get("vf_coef", 0.5)
        self.ent_coef   = params.get("ent_coef", 0.01)
        self.max_grad_norm = params.get("max_grad_norm", 0.5)

        self.net = ActorCritic(obs_dim, action_dim).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(),
                                    lr=params.get("lr", 3e-4))
        self.buffer = RolloutBuffer()

    def select_action(self, obs, evaluate=False):
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a, logp, _ = self.net.get_action(s, deterministic=evaluate)
            v = self.net.critic_forward(s)
        a_np = a.cpu().numpy().flatten()
        if evaluate:
            return a_np
        self._last_logp = logp.item()
        self._last_value = v.item()
        return a_np

    def store_transition(self, obs, action, reward, done):
        self.buffer.add(obs, action, reward, done, self._last_logp, self._last_value)

    def _compute_gae(self, rewards, values, dones, last_value):
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        values = values + [last_value]
        for t in reversed(range(T)):
            delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + np.array(values[:-1], dtype=np.float32)
        return advantages, returns

    def update(self, last_obs):
        if len(self.buffer) < self.batch_size:
            return {}

        with torch.no_grad():
            s_last = torch.as_tensor(last_obs, dtype=torch.float32,
                                     device=self.device).unsqueeze(0)
            last_value = self.net.critic_forward(s_last).item()

        advantages, returns = self._compute_gae(
            self.buffer.rewards, self.buffer.values, self.buffer.dones, last_value)

        s   = torch.as_tensor(np.array(self.buffer.states), dtype=torch.float32, device=self.device)
        a   = torch.as_tensor(np.array(self.buffer.actions), dtype=torch.float32, device=self.device)
        old_logp = torch.as_tensor(np.array(self.buffer.logps), dtype=torch.float32, device=self.device)
        adv = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret = torch.as_tensor(returns,    dtype=torch.float32, device=self.device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        N = len(self.buffer)
        idxs = np.arange(N)

        total_actor_loss, total_critic_loss, n_updates = 0.0, 0.0, 0

        for _ in range(self.epochs):
            np.random.shuffle(idxs)
            for start in range(0, N, self.batch_size):
                batch = idxs[start:start+self.batch_size]
                logp, entropy, value = self.net.evaluate_action(s[batch], a[batch])

                ratio = torch.exp(logp - old_logp[batch])
                surr1 = ratio * adv[batch]
                surr2 = torch.clamp(ratio, 1-self.clip_eps, 1+self.clip_eps) * adv[batch]
                actor_loss  = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(value, ret[batch])
                loss = actor_loss + self.vf_coef*critic_loss - self.ent_coef*entropy.mean()

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()

                total_actor_loss  += actor_loss.item()
                total_critic_loss += critic_loss.item()
                n_updates += 1

        self.buffer.clear()
        return {
            "actor_loss":  total_actor_loss / max(n_updates, 1),
            "critic_loss": total_critic_loss / max(n_updates, 1),
        }

    def save(self, path):
        torch.save({"net": self.net.state_dict()}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["net"])
        print(f"[PPOAgent] Loaded ← {path}")