import torch, time, numpy as np

# Đo inference time của Actor
from agents.sac_agents import SACAgent
import yaml

with open("configs/sac_config.yaml") as f: sac_cfg = yaml.safe_load(f)
lr  = sac_cfg.get("learning_rate", {})
sac = sac_cfg.get("sac", {})
params = {"actor_lr":3e-4,"critic_lr":3e-4,"alpha_lr":3e-4,
          "gamma":0.99,"tau":0.005,"grad_clip_critic":5.0,"grad_clip_actor":None}

agent = SACAgent(22, 6, params, "cpu")
agent.load("checkpoints/best.pth")

obs = torch.randn(1, 22)

# Warmup
for _ in range(100):
    agent.actor(obs)

# Đo 1000 lần
times = []
for _ in range(1000):
    t0 = time.perf_counter()
    agent.actor(obs)
    times.append((time.perf_counter() - t0) * 1000)

print(f"Inference time: {np.mean(times):.3f} ± {np.std(times):.3f} ms")
print(f"Min: {np.min(times):.3f} ms")
print(f"Max: {np.max(times):.3f} ms")
print(f"Throughput: {1000/np.mean(times):.0f} inferences/sec")