"""
Đo Loss values từ checkpoint đã train:
  - Critic loss
  - Actor loss  
  - Alpha (temperature)
  - Entropy

Chạy: python measure_loss.py
"""

import numpy as np
import torch
import yaml

from agents.sac_agents  import SACAgent
from agents.replay_buffer import ReplayBuffer
from envs.env import TableTennisEnv

# ── Load ──────────────────────────────────────────────────────
with open("configs/sac_config.yaml") as f: sac_cfg = yaml.safe_load(f)
with open("configs/env_config.yaml")  as f: env_cfg = yaml.safe_load(f)

lr  = sac_cfg.get("learning_rate", {})
sac = sac_cfg.get("sac", {})
buf = sac_cfg.get("buffer", sac_cfg.get("replay_buffer", {}))

params = {
    "actor_lr": lr.get("actor", 3e-4), "critic_lr": lr.get("critic", 3e-4),
    "alpha_lr": lr.get("alpha", 3e-4), "gamma": sac.get("gamma", 0.99),
    "tau": sac.get("tau", 0.005), "grad_clip_critic": 5.0, "grad_clip_actor": None,
}

print("[Loss] Loading agent...")
agent = SACAgent(22, 6, params, "cpu")
agent.load("checkpoints/best.pth")

# ── Fill buffer bằng eval episodes ───────────────────────────
print("[Loss] Collecting transitions...")
buffer = ReplayBuffer(state_dim=22, action_dim=6,
                      capacity=buf.get("capacity", 100000))

env = TableTennisEnv(
    urdf_path=env_cfg["robot"]["urdf_path"],
    render_mode=None,
    max_episode_steps=env_cfg["episode"]["max_steps"],
)
env.curriculum_alpha = 0.0

n_collect = 5000
collected  = 0

obs, _ = env.reset()
while collected < n_collect:
    action = agent.select_action(obs, evaluate=False)
    next_obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    buffer.add(obs, action, reward, next_obs, float(terminated))
    obs = next_obs
    collected += 1
    if done:
        obs, _ = env.reset()

env.close()
print(f"[Loss] Collected {collected} transitions.")

# ── Tính loss ─────────────────────────────────────────────────
print("[Loss] Computing losses (100 batches)...")

critic_losses = []
actor_losses  = []
alphas        = []
entropies     = []

for _ in range(100):
    metrics = agent.update(buffer, batch_size=256)
    if metrics:
        critic_losses.append(metrics.get("critic_loss", 0))
        actor_losses.append(metrics.get("actor_loss",  0))
        alphas.append(metrics.get("alpha",        0))
        entropies.append(metrics.get("entropy",   0))

print(f"\n{'='*50}")
print("LOSS VALUES (mean over 100 update batches)")
print(f"{'='*50}")
print(f"  Critic loss : {np.mean(critic_losses):.6f} ± {np.std(critic_losses):.6f}")
print(f"  Actor loss  : {np.mean(actor_losses):.6f}  ± {np.std(actor_losses):.6f}")
print(f"  Alpha (temp): {np.mean(alphas):.6f}        ± {np.std(alphas):.6f}")
print(f"  Entropy     : {np.mean(entropies):.6f}     ± {np.std(entropies):.6f}")
print(f"{'='*50}")
print("\nDùng các giá trị này cho Bảng metrics trong bài báo.")