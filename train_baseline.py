"""
train_baseline.py — Train baseline algorithms (PPO / TD3 / Pure SAC)
========================================================================
Tất cả baseline dùng ablation_mode="no_ik" (direct joint control),
KHÔNG có IK reference hay curriculum — đây là so sánh công bằng giữa
các thuật toán RL thuần túy, không phải so sánh kiến trúc residual.

Cách dùng:
  python train_baseline.py --algo ppo  --steps 300000
  python train_baseline.py --algo td3  --steps 300000
  python train_baseline.py --algo sac  --steps 300000   # Pure SAC (no_ik)
"""

import os
import time
import argparse
import yaml
import numpy as np
import torch
from collections import deque

from envs.env              import TableTennisEnv
from agents.sac_agents     import SACAgent
from agents.td3_agent      import TD3Agent
from agents.ddpg_agent     import DDPGAgent
from agents.ppo_agent      import PPOAgent
from agents.replay_buffer  import ReplayBuffer


def load_configs():
    with open("configs/env_config.yaml") as f: env_cfg = yaml.safe_load(f)
    with open("configs/sac_config.yaml")  as f: sac_cfg = yaml.safe_load(f)
    return env_cfg, sac_cfg


def make_env(env_cfg, render=False):
    return TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode="human" if render else None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
        ablation_mode="no_ik",   # direct joint control cho mọi baseline
    )


def make_agent(algo, obs_dim, action_dim, device):
    if algo == "sac":
        params = {"actor_lr":3e-4,"critic_lr":3e-4,"alpha_lr":3e-4,
                  "gamma":0.99,"tau":0.005,"grad_clip_critic":5.0,
                  "grad_clip_actor":None}
        return SACAgent(obs_dim, action_dim, params, device), "off-policy"
    elif algo == "td3":
        params = {"actor_lr":3e-4,"critic_lr":3e-4,"gamma":0.99,"tau":0.005,
                  "policy_noise":0.2,"noise_clip":0.5,"policy_freq":2,
                  "expl_noise":0.1}
        return TD3Agent(obs_dim, action_dim, params, device), "off-policy"
    elif algo == "ddpg":
        params = {"actor_lr":1e-4,"critic_lr":1e-3,"gamma":0.99,"tau":0.005,
                  "expl_noise":0.1}
        return DDPGAgent(obs_dim, action_dim, params, device), "off-policy"
    elif algo == "ppo":
        params = {"lr":3e-4,"gamma":0.99,"gae_lambda":0.95,"clip_eps":0.2,
                  "epochs":10,"batch_size":64,"vf_coef":0.5,"ent_coef":0.01}
        return PPOAgent(obs_dim, action_dim, params, device), "on-policy"
    else:
        raise ValueError(f"Unknown algo: {algo}")


def train(algo, total_steps, render=False):
    env_cfg, sac_cfg = load_configs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 42
    np.random.seed(seed); torch.manual_seed(seed)

    print(f"\n{'='*60}")
    print(f"BASELINE TRAINING: {algo.upper()}")
    print(f"{'='*60}\n")

    env = make_env(env_cfg, render)
    obs_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]

    agent, mode = make_agent(algo, obs_dim, action_dim, device)

    replay_buffer = None
    if mode == "off-policy":
        replay_buffer = ReplayBuffer(state_dim=obs_dim, action_dim=action_dim,
                                     capacity=1_000_000)

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        log_dir = f"runs_baseline/{algo}_{time.strftime('%Y%m%d_%H%M%S')}"
        writer = SummaryWriter(log_dir)
        print(f"[Baseline] TensorBoard → {log_dir}")
    except ImportError:
        pass

    save_dir = f"checkpoints_baseline/{algo}"
    os.makedirs(save_dir, exist_ok=True)

    warmup_steps = 1000 if mode == "off-policy" else 0
    batch_size   = 256
    eval_freq    = 20000
    rollout_len  = 2048   # PPO: số steps thu thập trước mỗi update

    ep_rewards = deque(maxlen=100)
    ep_hits    = deque(maxlen=100)

    obs, _ = env.reset(seed=seed)
    ep_reward, ep_hit = 0.0, False
    global_step = 0
    t_start = time.time()
    best_reward = -np.inf

    while global_step < total_steps:

        if mode == "off-policy":
            if global_step < warmup_steps:
                action = env.action_space.sample()
            else:
                action = agent.select_action(obs)
        else:  # PPO on-policy
            action = agent.select_action(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if mode == "off-policy":
            replay_buffer.add(obs, action, reward, next_obs, float(terminated))
        else:
            agent.store_transition(obs, action, reward, float(terminated))

        obs = next_obs
        ep_reward += reward
        global_step += 1
        if info.get("hit_occurred", False):
            ep_hit = True

        # ── Update ─────────────────────────────────────────────
        if mode == "off-policy" and global_step >= warmup_steps:
            metrics = agent.update(replay_buffer, batch_size)
            if writer and metrics and global_step % 500 == 0:
                for k, v in metrics.items():
                    writer.add_scalar(f"train/{k}", v, global_step)

        elif mode == "on-policy" and len(agent.buffer) >= rollout_len:
            metrics = agent.update(obs)
            if writer and metrics:
                for k, v in metrics.items():
                    writer.add_scalar(f"train/{k}", v, global_step)

        # ── episode end ───────────────────────────────────────
        if done:
            ep_rewards.append(ep_reward)
            ep_hits.append(float(ep_hit))
            if writer:
                writer.add_scalar("episode/reward", ep_reward, global_step)
                writer.add_scalar("episode/hit", float(ep_hit), global_step)

            if len(ep_rewards) % 20 == 0:
                fps = global_step / max(time.time()-t_start, 1)
                print(f"[{algo}] [{global_step:>7d}] "
                      f"reward={np.mean(ep_rewards):+7.2f}  "
                      f"hit={np.mean(ep_hits)*100:5.1f}%  fps={fps:.0f}")

            obs, _ = env.reset()
            ep_reward, ep_hit = 0.0, False

        # ── eval ─────────────────────────────────────────────
        if global_step % eval_freq == 0 and global_step > 0:
            eval_rewards, eval_hits = [], []
            for _ in range(10):
                o, _ = env.reset()
                er, eh, d2 = 0.0, False, False
                while not d2:
                    a = agent.select_action(o, evaluate=True)
                    o, r, t1, t2, inf = env.step(a)
                    er += r
                    if inf.get("hit_occurred", False): eh = True
                    d2 = t1 or t2
                eval_rewards.append(er)
                eval_hits.append(float(eh))
            mean_r = np.mean(eval_rewards)
            print(f"  [EVAL @ {global_step}] reward={mean_r:+.2f}  "
                  f"hit={np.mean(eval_hits)*100:.1f}%")
            if writer:
                writer.add_scalar("eval/mean_reward", mean_r, global_step)
                writer.add_scalar("eval/hit_rate", np.mean(eval_hits), global_step)
            if mean_r > best_reward:
                best_reward = mean_r
                agent.save(os.path.join(save_dir, "best.pth"))

    agent.save(os.path.join(save_dir, "final.pth"))
    env.close()
    if writer: writer.close()
    print(f"\n[Baseline] {algo.upper()} DONE. Saved to {save_dir}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo",  type=str, required=True, choices=["ppo","td3","ddpg","sac"])
    p.add_argument("--steps", type=int, default=300000)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    train(args.algo, args.steps, args.render)