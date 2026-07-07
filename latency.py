"""
Đo độ trễ toàn bộ control loop:
  - Inference time (Actor forward pass)
  - IK computation time
  - Total step time (inference + env.step)

Chạy: python measure_latency.py
"""

import time
import numpy as np
import torch
import yaml

from agents.sac_agents import SACAgent
from envs.env import TableTennisEnv

# ── Load agent ────────────────────────────────────────────────
with open("configs/sac_config.yaml") as f: sac_cfg = yaml.safe_load(f)
with open("configs/env_config.yaml")  as f: env_cfg = yaml.safe_load(f)

lr  = sac_cfg.get("learning_rate", {})
sac = sac_cfg.get("sac", {})
params = {
    "actor_lr": lr.get("actor", 3e-4), "critic_lr": lr.get("critic", 3e-4),
    "alpha_lr": lr.get("alpha", 3e-4), "gamma": sac.get("gamma", 0.99),
    "tau": sac.get("tau", 0.005), "grad_clip_critic": 5.0, "grad_clip_actor": None,
}

agent = SACAgent(22, 6, params, "cpu")
agent.load("checkpoints/best.pth")
agent.actor.eval()

# ── 1. Inference time (Actor only) ───────────────────────────
print("\n[1] Đo Actor inference time...")
obs_tensor = torch.randn(1, 22)

# warmup
for _ in range(200):
    with torch.no_grad():
        agent.actor(obs_tensor)

times_inference = []
for _ in range(2000):
    t0 = time.perf_counter()
    with torch.no_grad():
        agent.actor(obs_tensor)
    times_inference.append((time.perf_counter() - t0) * 1000)

print(f"  Inference mean : {np.mean(times_inference):.4f} ms")
print(f"  Inference std  : {np.std(times_inference):.4f} ms")
print(f"  Inference min  : {np.min(times_inference):.4f} ms")
print(f"  Inference max  : {np.max(times_inference):.4f} ms")
print(f"  Throughput     : {1000/np.mean(times_inference):.0f} inferences/s")

# ── 2. Control loop latency (inference + decode) ─────────────
print("\n[2] Đo control loop latency (inference + decode)...")
obs_np = np.random.randn(22).astype(np.float32)

times_control = []
for _ in range(2000):
    t0 = time.perf_counter()
    action = agent.select_action(obs_np, evaluate=True)
    times_control.append((time.perf_counter() - t0) * 1000)

print(f"  Control mean   : {np.mean(times_control):.4f} ms")
print(f"  Control std    : {np.std(times_control):.4f} ms")
print(f"  Control min    : {np.min(times_control):.4f} ms")
print(f"  Control max    : {np.max(times_control):.4f} ms")

# ── 3. Tổng hợp so với control budget ────────────────────────
control_budget = 1000.0 / 60.0  # ms tại 60 Hz
inf_mean = np.mean(times_inference)
ctl_mean = np.mean(times_control)

print(f"\n[3] So sánh với control budget (60 Hz = {control_budget:.2f} ms):")
print(f"  Inference    : {inf_mean:.4f} ms  ({inf_mean/control_budget*100:.3f}% budget)")
print(f"  Control loop : {ctl_mean:.4f} ms  ({ctl_mean/control_budget*100:.3f}% budget)")
print(f"  Còn lại      : {control_budget - ctl_mean:.2f} ms  cho IK, sensor, comm")
print(f"  Real-time OK : {'YES' if ctl_mean < control_budget else 'NO'}")