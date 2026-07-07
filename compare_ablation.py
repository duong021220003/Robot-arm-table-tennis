"""
compare_ablation.py — So sánh tất cả ablation variants
=========================================================
Cách dùng:
  python compare_ablation.py
  python compare_ablation.py --episodes 100
"""

import os
import argparse
import yaml
import numpy as np
import torch

from envs.env          import TableTennisEnv
from agents.sac_agents import SACAgent


VARIANTS = {
    "Full (Proposed)":  {"ablation_mode": "full",          "ckpt": "checkpoints/best.pth"},
    "No Curriculum":     {"ablation_mode": "no_curriculum", "ckpt": "checkpoints_ablation/no_curriculum/best.pth"},
    "No IK (Pure SAC)":  {"ablation_mode": "no_ik",         "ckpt": "checkpoints_ablation/no_ik/best.pth"},
    "No Residual (Pure IK)": {"ablation_mode": "no_residual", "ckpt": None},  # không cần checkpoint
}


def load_configs():
    with open("configs/env_config.yaml") as f: env_cfg = yaml.safe_load(f)
    with open("configs/sac_config.yaml")  as f: sac_cfg = yaml.safe_load(f)
    return env_cfg, sac_cfg


def extract_sac_params(sac_cfg):
    lr  = sac_cfg.get("learning_rate", {})
    sac = sac_cfg.get("sac", {})
    return {
        "actor_lr": lr.get("actor", 3e-4), "critic_lr": lr.get("critic", 3e-4),
        "alpha_lr": lr.get("alpha", 3e-4), "gamma": sac.get("gamma", 0.99),
        "tau": sac.get("tau", 0.005), "grad_clip_critic": 5.0,
        "grad_clip_actor": None,
    }


def evaluate_variant(name, ablation_mode, ckpt_path, env_cfg, sac_params,
                      n_episodes=50, hit_wait_sec=2.0):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode=None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
        ablation_mode=ablation_mode,
    )
    env.curriculum_alpha = 0.0
    hit_wait_steps = int(hit_wait_sec / env.control_dt)

    obs_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]

    agent = None
    if ckpt_path and os.path.exists(ckpt_path):
        agent = SACAgent(obs_dim, action_dim, sac_params, device)
        agent.load(ckpt_path)
    elif ckpt_path:
        print(f"  [WARN] Checkpoint not found: {ckpt_path} — skipping {name}")
        env.close()
        return None

    rewards, hits, lands = [], [], []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_hit    = False     # ← FIX: theo dõi hit xuyên suốt episode
        ep_land   = False
        hit_step  = None
        done      = False

        while not done:
            if agent is not None:
                action = agent.select_action(obs, evaluate=True)
            else:
                # no_residual mode: action không quan trọng (env tự dùng IK)
                action = np.zeros(action_dim, dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward

            # ── FIX: ghi nhận hit lần đầu, không bị overwrite bởi step sau ──
            if info.get("hit_occurred", False) and not ep_hit:
                ep_hit   = True
                hit_step = info.get("step", 0)

            # ── chờ thêm hit_wait_steps sau khi hit rồi mới kết thúc ────────
            if ep_hit and hit_step is not None and \
               (info.get("step", 0) - hit_step) >= hit_wait_steps:
                break

            done = terminated or truncated

        # check land sau khi episode kết thúc
        if hasattr(env, "reward_fn") and env.reward_fn is not None:
            ep_land = bool(env.reward_fn._land_done)

        rewards.append(ep_reward)
        hits.append(float(ep_hit))
        lands.append(float(ep_land))

    env.close()
    return {
        "name":        name,
        "mean_reward": np.mean(rewards),
        "std_reward":  np.std(rewards),
        "hit_rate":    np.mean(hits),
        "land_rate":   np.mean(lands),
    }


def main(n_episodes=50):
    env_cfg, sac_cfg = load_configs()
    sac_params = extract_sac_params(sac_cfg)

    results = []
    for name, cfg in VARIANTS.items():
        print(f"\nEvaluating: {name} ...")
        r = evaluate_variant(name, cfg["ablation_mode"], cfg["ckpt"],
                             env_cfg, sac_params, n_episodes)
        if r:
            results.append(r)
            print(f"  reward={r['mean_reward']:+.2f}±{r['std_reward']:.2f}  "
                  f"hit={r['hit_rate']*100:.1f}%  land={r['land_rate']*100:.1f}%")

            # sanity check: land rate KHÔNG được lớn hơn hit rate
            if r['land_rate'] > r['hit_rate']:
                print(f"  [WARNING] land_rate ({r['land_rate']*100:.1f}%) > "
                      f"hit_rate ({r['hit_rate']*100:.1f}%) — kiểm tra lại logic!")

    print(f"\n{'='*80}")
    print("ABLATION STUDY RESULTS")
    print(f"{'='*80}")
    print(f"{'Variant':<24} {'Reward':>16} {'Hit Rate':>10} {'Land Rate':>10}")
    print(f"{'-'*80}")
    for r in results:
        print(f"{r['name']:<24} "
              f"{r['mean_reward']:>8.2f}±{r['std_reward']:<6.2f} "
              f"{r['hit_rate']*100:>9.1f}% "
              f"{r['land_rate']*100:>9.1f}%")
    print(f"{'='*80}")

    print("\nMarkdown table (copy vào bài báo):\n")
    print("| Variant | Reward | Hit Rate | Land Rate |")
    print("|---|---|---|---|")
    for r in results:
        print(f"| {r['name']} | {r['mean_reward']:+.2f}±{r['std_reward']:.2f} "
              f"| {r['hit_rate']*100:.1f}% | {r['land_rate']*100:.1f}% |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--hit_wait", type=float, default=2.0)
    args = p.parse_args()
    main(args.episodes)