"""
compare_baselines.py — So sánh Full (Proposed) với PPO/TD3/Pure SAC
========================================================================
Cách dùng:
  python compare_baselines.py --episodes 50
"""

import os
import argparse
import yaml
import numpy as np
import torch

from envs.env             import TableTennisEnv
from agents.sac_agents    import SACAgent
from agents.td3_agent     import TD3Agent
from agents.ddpg_agent    import DDPGAgent
from agents.ppo_agent     import PPOAgent


BASELINES = {
    "Full (Proposed)": {
        "algo": "sac", "ablation_mode": "full",
        "ckpt": "checkpoints/best.pth",
    },
    "PPO (baseline)": {
        "algo": "ppo", "ablation_mode": "no_ik",
        "ckpt": "checkpoints_baseline/ppo/best.pth",
    },
    "DDPG (baseline)": {
        "algo": "ddpg", "ablation_mode": "no_ik",
        "ckpt": "checkpoints_baseline/ddpg/best.pth",
    },
    "TD3 (baseline)": {
        "algo": "td3", "ablation_mode": "no_ik",
        "ckpt": "checkpoints_baseline/td3/best.pth",
    },
    "Pure SAC (baseline)": {
        "algo": "sac", "ablation_mode": "no_ik",
        "ckpt": "checkpoints_ablation/no_ik/best.pth",  # dùng CHUNG checkpoint với ablation "No IK"
    },
}


def load_configs():
    with open("configs/env_config.yaml") as f: env_cfg = yaml.safe_load(f)
    with open("configs/sac_config.yaml")  as f: sac_cfg = yaml.safe_load(f)
    return env_cfg, sac_cfg


def make_agent(algo, obs_dim, action_dim, device):
    if algo == "sac":
        params = {"actor_lr":3e-4,"critic_lr":3e-4,"alpha_lr":3e-4,
                  "gamma":0.99,"tau":0.005,"grad_clip_critic":5.0,
                  "grad_clip_actor":None}
        return SACAgent(obs_dim, action_dim, params, device)
    elif algo == "td3":
        params = {"actor_lr":3e-4,"critic_lr":3e-4,"gamma":0.99,"tau":0.005,
                  "policy_noise":0.2,"noise_clip":0.5,"policy_freq":2,
                  "expl_noise":0.1}
        return TD3Agent(obs_dim, action_dim, params, device)
    elif algo == "ddpg":
        params = {"actor_lr":1e-4,"critic_lr":1e-3,"gamma":0.99,"tau":0.005,
                  "expl_noise":0.1}
        return DDPGAgent(obs_dim, action_dim, params, device)
    elif algo == "ppo":
        params = {"lr":3e-4,"gamma":0.99,"gae_lambda":0.95,"clip_eps":0.2,
                  "epochs":10,"batch_size":64,"vf_coef":0.5,"ent_coef":0.01}
        return PPOAgent(obs_dim, action_dim, params, device)


def evaluate_one(name, cfg, env_cfg, n_episodes=50, hit_wait_sec=2.0):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode=None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
        ablation_mode=cfg["ablation_mode"],
    )
    env.curriculum_alpha = 0.0
    hit_wait_steps = int(hit_wait_sec / env.control_dt)

    obs_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]

    if not os.path.exists(cfg["ckpt"]):
        print(f"  [WARN] Checkpoint không tồn tại: {cfg['ckpt']} — skip {name}")
        env.close()
        return None

    agent = make_agent(cfg["algo"], obs_dim, action_dim, device)
    agent.load(cfg["ckpt"])

    rewards, hits, lands = [], [], []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_reward, ep_hit, hit_step, done = 0.0, False, None, False

        while not done:
            action = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward

            if info.get("hit_occurred", False) and not ep_hit:
                ep_hit = True
                hit_step = info.get("step", 0)

            if ep_hit and hit_step is not None and \
               (info.get("step", 0) - hit_step) >= hit_wait_steps:
                break

            done = terminated or truncated

        ep_land = False
        if hasattr(env, "reward_fn") and env.reward_fn is not None:
            ep_land = bool(env.reward_fn._land_done)

        rewards.append(ep_reward)
        hits.append(float(ep_hit))
        lands.append(float(ep_land))

    env.close()
    return {
        "name": name,
        "mean_reward": np.mean(rewards), "std_reward": np.std(rewards),
        "hit_rate": np.mean(hits), "land_rate": np.mean(lands),
    }


def main(n_episodes=50):
    env_cfg, _ = load_configs()
    results = []

    for name, cfg in BASELINES.items():
        print(f"\nEvaluating: {name} ...")
        r = evaluate_one(name, cfg, env_cfg, n_episodes)
        if r:
            results.append(r)
            print(f"  reward={r['mean_reward']:+.2f}±{r['std_reward']:.2f}  "
                  f"hit={r['hit_rate']*100:.1f}%  land={r['land_rate']*100:.1f}%")

    print(f"\n{'='*80}")
    print("BASELINE COMPARISON RESULTS")
    print(f"{'='*80}")
    print(f"{'Method':<24} {'Reward':>16} {'Hit Rate':>10} {'Land Rate':>10}")
    print(f"{'-'*80}")
    for r in results:
        print(f"{r['name']:<24} {r['mean_reward']:>8.2f}±{r['std_reward']:<6.2f} "
              f"{r['hit_rate']*100:>9.1f}% {r['land_rate']*100:>9.1f}%")
    print(f"{'='*80}")

    print("\nMarkdown table (copy vào bài báo):\n")
    print("| Method | Reward | Hit Rate | Land Rate |")
    print("|---|---|---|---|")
    for r in results:
        print(f"| {r['name']} | {r['mean_reward']:+.2f}±{r['std_reward']:.2f} "
              f"| {r['hit_rate']*100:.1f}% | {r['land_rate']*100:.1f}% |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=50)
    args = p.parse_args()
    main(args.episodes)