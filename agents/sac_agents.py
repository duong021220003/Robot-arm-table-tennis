"""
agents/sac_agent.py
===================
Soft Actor-Critic (SAC) — Haarnoja et al. 2018/2019.

Fixes so với version trước:
  1. log_prob.detach() ngay trong _update_actor → alpha update an toàn.
  2. Grad clip đọc từ cfg thay vì hardcode.
  3. cfg nhận dict phẳng (phần "sac" của sac_config.yaml).
"""

import os
import torch
import torch.nn.functional as F
import numpy as np

from agents.actor         import Actor
from agents.critic        import Critic
from agents.replay_buffer import ReplayBuffer


class SACAgent:
    """
    Parameters
    ----------
    state_dim  : int
    action_dim : int
    cfg        : dict   phần cfg["sac"] từ sac_config.yaml
    device     : str
    """

    def __init__(
        self,
        state_dim:  int,
        action_dim: int,
        cfg:        dict,
        device:     str = "cuda",
    ):
        self.device     = device
        self.action_dim = action_dim

        # ── Actor ─────────────────────────────────────────────────
        self.actor = Actor(state_dim, action_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=cfg["actor_lr"]
        )

        # ── Critic (twin Q) ───────────────────────────────────────
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.eval()
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg["critic_lr"]
        )

        # ── Temperature α ─────────────────────────────────────────
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=cfg["alpha_lr"]
        )
        # H_target = -|A|  (Haarnoja et al. 2019)
        self.target_entropy = -float(action_dim)

        # ── Hyperparams ───────────────────────────────────────────
        self.gamma = cfg["gamma"]
        self.tau   = cfg["tau"]

        # grad clip — None = disabled
        self.grad_clip_critic = cfg.get("grad_clip_critic", None)
        self.grad_clip_actor  = cfg.get("grad_clip_actor",  None)

    # ──────────────────────────────────────────────────────────────

    @property
    def alpha(self) -> torch.Tensor:
        """Temperature α — luôn dương nhờ exp."""
        return self.log_alpha.exp()

    # ──────────────────────────────────────────────────────────────
    # Select action
    # ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def select_action(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        """
        evaluate=False : stochastic  (train)
        evaluate=True  : deterministic (test)
        """
        t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.actor.eval()
        action = self.actor.deterministic(t) if evaluate else self.actor.sample(t)[0]
        self.actor.train()
        return action.cpu().numpy()[0]

    # ──────────────────────────────────────────────────────────────
    # Main update
    # ──────────────────────────────────────────────────────────────

    def update(self, replay_buffer: ReplayBuffer, batch_size: int) -> dict:
        """
        Sample buffer một lần, update theo thứ tự chuẩn SAC:
        Critic → Actor → Alpha → Soft-update target.
        """
        if not replay_buffer.is_ready(batch_size):
            return {}

        s, a, r, ns, d = [t.to(self.device)
                           for t in replay_buffer.sample(batch_size)]

        critic_loss           = self._update_critic(s, a, r, ns, d)
        actor_loss, log_prob  = self._update_actor(s)       # log_prob detached
        alpha_loss            = self._update_alpha(log_prob)
        self._soft_update_target()

        return {
            "critic_loss": critic_loss,
            "actor_loss":  actor_loss,
            "alpha_loss":  alpha_loss,
            "alpha":       self.alpha.item(),
        }

    # ──────────────────────────────────────────────────────────────
    # Critic update
    # ──────────────────────────────────────────────────────────────

    def _update_critic(self, s, a, r, ns, d) -> float:
        with torch.no_grad():
            na, next_log_prob = self.actor.sample(ns)
            q1_t, q2_t = self.critic_target(ns, na)
            q_next = torch.min(q1_t, q2_t) - self.alpha * next_log_prob
            target = r + (1.0 - d) * self.gamma * q_next

        q1, q2      = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.grad_clip_critic is not None:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.grad_clip_critic
            )
        self.critic_optimizer.step()

        return critic_loss.item()

    # ──────────────────────────────────────────────────────────────
    # Actor update
    # ──────────────────────────────────────────────────────────────

    def _update_actor(self, s):
        """
        Returns (actor_loss float, log_prob detached Tensor).
        log_prob detached ngay tại đây để _update_alpha dùng an toàn.
        """
        # freeze critic — tiết kiệm compute
        for p in self.critic.parameters():
            p.requires_grad = False

        new_a, log_prob = self.actor.sample(s)
        q = self.critic.q_min(s, new_a)

        # Maximize  E[Q - α·H]  ↔  Minimize  α·log_π - Q
        actor_loss = (self.alpha.detach() * log_prob - q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        if self.grad_clip_actor is not None:
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.grad_clip_actor
            )
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        return actor_loss.item(), log_prob.detach()   # ← detach ở đây

    # ──────────────────────────────────────────────────────────────
    # Alpha update
    # ──────────────────────────────────────────────────────────────

    def _update_alpha(self, log_prob: torch.Tensor) -> float:
        """
        log_prob đã được detach từ _update_actor.
        Tăng α khi entropy < H_target (khuyến khích explore).
        Giảm α khi entropy > H_target (khai thác nhiều hơn).
        """
        alpha_loss = -(
            self.log_alpha * (log_prob + self.target_entropy)
        ).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        return alpha_loss.item()

    # ──────────────────────────────────────────────────────────────
    # Soft target update (Polyak averaging)
    # ──────────────────────────────────────────────────────────────

    def _soft_update_target(self):
        """θ' ← τ·θ + (1−τ)·θ'"""
        for p, pt in zip(self.critic.parameters(),
                         self.critic_target.parameters()):
            pt.data.copy_(self.tau * p.data + (1.0 - self.tau) * pt.data)

    # ──────────────────────────────────────────────────────────────
    # Save / Load
    # ──────────────────────────────────────────────────────────────

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "actor":            self.actor.state_dict(),
            "critic":           self.critic.state_dict(),
            "critic_target":    self.critic_target.state_dict(),
            "actor_optimizer":  self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer":  self.alpha_optimizer.state_dict(),
            "log_alpha":        self.log_alpha.data,
        }, path)
        print(f"[SACAgent] Saved → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])
        self.log_alpha.data = ckpt["log_alpha"]
        print(f"[SACAgent] Loaded ← {path}")