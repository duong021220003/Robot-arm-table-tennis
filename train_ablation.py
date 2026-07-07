"""
train_ablation.py — Train từng biến thể ablation study
========================================================
Cách dùng:
  python train_ablation.py --variant full          --steps 300000
  python train_ablation.py --variant no_curriculum --steps 300000
  python train_ablation.py --variant no_ik         --steps 300000

Variants:
  full           : IK + Curriculum (0.7→0.0) + Residual SAC  [PROPOSED]
  no_curriculum  : IK + Residual SAC, alpha=0 cố định từ đầu
  no_ik          : Pure SAC, action điều khiển trực tiếp joint (không IK)
  no_residual    : Pure IK, không cần train (baseline mechanical)
"""

import os
import time
import argparse
import yaml
import numpy as np
import torch
from collections import deque

from envs.env             import TableTennisEnv
from agents.sac_agents    import SACAgent
from agents.replay_buffer import ReplayBuffer


VARIANT_CONFIGS = {
    "full": {
        "ablation_mode": "full",
        "alpha_start": 0.7, "alpha_mid": 0.2, "alpha_end": 0.0,
        "description": "IK + Curriculum + Residual (Proposed)",
    },
    "no_curriculum": {
        "ablation_mode": "no_curriculum",
        "alpha_start": 0.0, "alpha_mid": 0.0, "alpha_end": 0.0,
        "description": "IK + Residual, alpha=0 fixed (no annealing)",
    },
    "no_ik": {
        "ablation_mode": "no_ik",
        "alpha_start": 0.0, "alpha_mid": 0.0, "alpha_end": 0.0,
        "description": "Pure SAC, direct joint control (no IK reference)",
    },
}


def load_configs():
    with open("configs/env_config.yaml") as f: env_cfg = yaml.safe_load(f)
    with open("configs/sac_config.yaml")  as f: sac_cfg = yaml.safe_load(f)
    return env_cfg, sac_cfg


def extract_sac_params(sac_cfg):
    lr  = sac_cfg.get("learning_rate", {})
    sac = sac_cfg.get("sac", {})
    return {
        "actor_lr":         lr.get("actor",  3e-4),
        "critic_lr":        lr.get("critic", 3e-4),
        "alpha_lr":         lr.get("alpha",  3e-4),
        "gamma":            sac.get("gamma", 0.99),
        "tau":              sac.get("tau",   0.005),
        "grad_clip_critic": sac.get("grad_clip_critic", 5.0),
        "grad_clip_actor":  sac.get("grad_clip_actor",  None),
    }


def get_curriculum_alpha(step, curriculum_steps, alpha_start, alpha_mid, alpha_end):
    if alpha_start == alpha_mid == alpha_end:
        return alpha_start   # constant alpha (no_curriculum, no_ik variants)
    if step <= curriculum_steps:
        t = step / max(curriculum_steps, 1)
        return alpha_start + t * (alpha_mid - alpha_start)
    elif step <= 2 * curriculum_steps:
        t = (step - curriculum_steps) / max(curriculum_steps, 1)
        return alpha_mid + t * (alpha_end - alpha_mid)
    else:
        return alpha_end


def make_env(env_cfg, ablation_mode, render=False):
    return TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode="human" if render else None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
        ablation_mode=ablation_mode,
    )


def evaluate_quick(agent, env_cfg, ablation_mode, n_episodes=10):
    env = make_env(env_cfg, ablation_mode, render=False)
    env.curriculum_alpha = 0.0
    total_reward, hit_count, land_count = 0.0, 0, 0

    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        total_reward += ep_reward
        if info.get("hit_occurred", False):
            hit_count += 1
        if hasattr(env, "reward_fn") and env.reward_fn is not None:
            if env.reward_fn._land_done:
                land_count += 1

    env.close()
    return {
        "mean_reward": total_reward / n_episodes,
        "hit_rate":    hit_count    / n_episodes,
        "land_rate":   land_count   / n_episodes,
    }


def train_variant(variant_name, total_steps, render=False):
    if variant_name not in VARIANT_CONFIGS:
        raise ValueError(f"Unknown variant: {variant_name}. "
                         f"Choose from {list(VARIANT_CONFIGS.keys())}")

    cfg = VARIANT_CONFIGS[variant_name]
    print(f"\n{'='*60}")
    print(f"ABLATION VARIANT: {variant_name}")
    print(f"  {cfg['description']}")
    print(f"{'='*60}\n")

    env_cfg, sac_cfg = load_configs()
    sac_params = extract_sac_params(sac_cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed   = sac_cfg.get("seed", 42)
    np.random.seed(seed); torch.manual_seed(seed)

    env = make_env(env_cfg, cfg["ablation_mode"], render=render)
    obs_dim    = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    replay_buffer = ReplayBuffer(state_dim=obs_dim, action_dim=action_dim,
                                  capacity=1_000_000)
    agent = SACAgent(obs_dim, action_dim, sac_params, device)

    # TensorBoard riêng cho mỗi variant
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        log_dir = f"runs_ablation/{variant_name}_{time.strftime('%Y%m%d_%H%M%S')}"
        writer = SummaryWriter(log_dir)
        print(f"[Ablation] TensorBoard → {log_dir}")
    except ImportError:
        pass

    save_dir = f"checkpoints_ablation/{variant_name}"
    os.makedirs(save_dir, exist_ok=True)

    warmup_steps  = 1000
    batch_size    = 256
    eval_freq     = 20000
    cur_steps     = 100000   # 1/3 của 300k cho mỗi phase

    ep_rewards = deque(maxlen=100)
    ep_hits    = deque(maxlen=100)

    alpha = get_curriculum_alpha(0, cur_steps, cfg["alpha_start"],
                                  cfg["alpha_mid"], cfg["alpha_end"])
    env.curriculum_alpha = alpha

    obs, _      = env.reset(seed=seed)
    ep_reward   = 0.0
    ep_hit      = False
    global_step = 0
    t_start     = time.time()
    best_reward = -np.inf

    while global_step < total_steps:
        alpha = get_curriculum_alpha(global_step, cur_steps, cfg["alpha_start"],
                                      cfg["alpha_mid"], cfg["alpha_end"])
        env.curriculum_alpha = alpha

        if global_step < warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        replay_buffer.add(obs, action, reward, next_obs, float(terminated))
        obs        = next_obs
        ep_reward += reward
        global_step += 1

        if info.get("hit_occurred", False):
            ep_hit = True

        if global_step >= warmup_steps:
            metrics = agent.update(replay_buffer, batch_size)
            if writer and metrics and global_step % 500 == 0:
                for k, v in metrics.items():
                    writer.add_scalar(f"train/{k}", v, global_step)

        if done:
            ep_rewards.append(ep_reward)
            ep_hits.append(float(ep_hit))
            if writer:
                writer.add_scalar("episode/reward", ep_reward, global_step)
                writer.add_scalar("episode/hit", float(ep_hit), global_step)

            if global_step >= warmup_steps and len(ep_rewards) % 20 == 0:
                fps = global_step / max(time.time()-t_start, 1)
                print(f"[{variant_name}] [{global_step:>7d}] "
                      f"reward={np.mean(ep_rewards):+7.2f}  "
                      f"hit={np.mean(ep_hits)*100:5.1f}%  "
                      f"α={alpha:.2f}  fps={fps:.0f}")

            obs, _ = env.reset()
            ep_reward = 0.0
            ep_hit = False

        if global_step >= warmup_steps and global_step % eval_freq == 0:
            result = evaluate_quick(agent, env_cfg, cfg["ablation_mode"], 10)
            print(f"  [EVAL @ {global_step}] reward={result['mean_reward']:+.2f}  "
                  f"hit={result['hit_rate']*100:.1f}%  land={result['land_rate']*100:.1f}%")
            if writer:
                writer.add_scalar("eval/mean_reward", result["mean_reward"], global_step)
                writer.add_scalar("eval/hit_rate", result["hit_rate"], global_step)
            if result["mean_reward"] > best_reward:
                best_reward = result["mean_reward"]
                agent.save(os.path.join(save_dir, "best.pth"))

    agent.save(os.path.join(save_dir, "final.pth"))
    env.close()
    if writer: writer.close()

    print(f"\n[Ablation] {variant_name} DONE. Saved to {save_dir}/")
    return save_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", type=str, required=True,
                   choices=list(VARIANT_CONFIGS.keys()))
    p.add_argument("--steps",   type=int, default=300000)
    p.add_argument("--render",  action="store_true")
    args = p.parse_args()
    train_variant(args.variant, args.steps, args.render)