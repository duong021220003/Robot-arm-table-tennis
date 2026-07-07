"""
evaluate.py
===========
Đánh giá robot sau khi train.

Cách dùng:
  python evaluate.py --checkpoint checkpoints/best.pth --render
  python evaluate.py --checkpoint checkpoints/best.pth --episodes 100
  python evaluate.py --checkpoint checkpoints/best.pth --compare checkpoints/final.pth
  python evaluate.py --all --episodes 20
"""

import os
import argparse
import yaml
import numpy as np
import torch

from envs.env          import TableTennisEnv
from agents.sac_agents import SACAgent


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

def load_configs():
    with open("configs/env_config.yaml") as f: env_cfg = yaml.safe_load(f)
    with open("configs/sac_config.yaml") as f: sac_cfg = yaml.safe_load(f)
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


# ─────────────────────────────────────────────────────────────
# Evaluate một checkpoint
# ─────────────────────────────────────────────────────────────

def evaluate_checkpoint(
    checkpoint_path: str,
    env_cfg:         dict,
    sac_params:      dict,
    n_episodes:      int   = 50,
    render:          bool  = False,
    render_speed:    float = 6.0,
    alpha:           float = 0.0,
    hit_wait_sec:    float = 2.0,   # giây chờ sau khi hit trước khi reset
    verbose:         bool  = True,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode="human" if render else None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
        render_speed=render_speed,
    )
    env.curriculum_alpha = alpha

    # số steps tương đương hit_wait_sec
    hit_wait_steps = int(hit_wait_sec / env.control_dt)

    obs_dim    = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = SACAgent(obs_dim, action_dim, sac_params, device)
    agent.load(checkpoint_path)

    rewards      = []
    lengths      = []
    hits         = []
    lands        = []
    time_to_hits = []

    if verbose:
        print(f"\n{'='*62}")
        print(f"Evaluating : {checkpoint_path}")
        print(f"Episodes   : {n_episodes}  |  Alpha: {alpha}"
              f"  |  Hit wait: {hit_wait_sec}s")
        print(f"{'='*62}")
        print(f"{'EP':>4}  {'Reward':>9}  {'Len':>5}  {'Hit':>4}"
              f"  {'Land':>5}  {'T2Hit':>6}")
        print(f"{'-'*52}")

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward  = 0.0
        ep_length  = 0
        ep_hit     = False
        ep_land    = False
        ep_t2hit   = None
        hit_step   = None   # step index khi hit xảy ra

        done = False
        while not done:
            action = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_length += 1

            # ghi nhận hit lần đầu
            if info.get("hit_occurred", False) and not ep_hit:
                ep_hit   = True
                hit_step = ep_length
                ep_t2hit = info.get("time_to_hit", None)

            # sau khi hit, chờ hit_wait_steps rồi chuyển episode mới
            if ep_hit and (ep_length - hit_step) >= hit_wait_steps:
                break

            done = terminated or truncated

        # check land
        if hasattr(env, "reward_fn") and env.reward_fn is not None:
            ep_land = env.reward_fn._land_done

        rewards.append(ep_reward)
        lengths.append(ep_length)
        hits.append(float(ep_hit))
        lands.append(float(ep_land))
        if ep_t2hit is not None:
            time_to_hits.append(ep_t2hit)

        if verbose:
            t2h_str = f"{ep_t2hit:.2f}s" if ep_t2hit is not None else "  N/A"
            print(f"{ep+1:>4}  {ep_reward:>+9.2f}  {ep_length:>5}"
                  f"  {'✓' if ep_hit else '✗':>4}"
                  f"  {'✓' if ep_land else '✗':>5}"
                  f"  {t2h_str:>6}")

    env.close()

    results = {
        "mean_reward": float(np.mean(rewards)),
        "std_reward":  float(np.std(rewards)),
        "min_reward":  float(np.min(rewards)),
        "max_reward":  float(np.max(rewards)),
        "hit_rate":    float(np.mean(hits)),
        "land_rate":   float(np.mean(lands)),
        "mean_length": float(np.mean(lengths)),
        "mean_t2hit":  float(np.mean(time_to_hits)) if time_to_hits else None,
        "n_episodes":  n_episodes,
        "checkpoint":  checkpoint_path,
    }

    if verbose:
        _print_summary(results)

    return results


def _print_summary(r: dict):
    print(f"\n{'='*62}")
    print(f"SUMMARY — {r['checkpoint']}")
    print(f"{'='*62}")
    print(f"  Episodes   : {r['n_episodes']}")
    print(f"  Reward     : {r['mean_reward']:+.2f} ± {r['std_reward']:.2f}"
          f"  (min={r['min_reward']:+.1f}, max={r['max_reward']:+.1f})")
    print(f"  Hit rate   : {r['hit_rate']*100:.1f}%")
    print(f"  Land rate  : {r['land_rate']*100:.1f}%"
          f"  (bóng sang bàn đối phương)")
    print(f"  Mean length: {r['mean_length']:.1f} steps")
    if r["mean_t2hit"] is not None:
        print(f"  Mean T2Hit : {r['mean_t2hit']:.3f}s")
    print(f"{'='*62}\n")


# ─────────────────────────────────────────────────────────────
# So sánh 2 checkpoint
# ─────────────────────────────────────────────────────────────

def compare_checkpoints(ckpt_a, ckpt_b, env_cfg, sac_params,
                         n_episodes=30, render=False, hit_wait_sec=2.0):
    print("\n🔵 Evaluating checkpoint A...")
    res_a = evaluate_checkpoint(ckpt_a, env_cfg, sac_params,
                                 n_episodes=n_episodes, render=render,
                                 hit_wait_sec=hit_wait_sec, verbose=True)

    print("\n🟠 Evaluating checkpoint B...")
    res_b = evaluate_checkpoint(ckpt_b, env_cfg, sac_params,
                                 n_episodes=n_episodes, render=render,
                                 hit_wait_sec=hit_wait_sec, verbose=True)

    print(f"\n{'='*62}")
    print("COMPARISON")
    print(f"{'='*62}")
    print(f"{'Metric':<22} {'A':>12} {'B':>12} {'Winner':>8}")
    print(f"{'-'*56}")

    metrics = [
        ("Mean Reward",  "mean_reward", True),
        ("Hit Rate %",   "hit_rate",    True),
        ("Land Rate %",  "land_rate",   True),
        ("Mean Length",  "mean_length", False),
    ]
    for label, key, higher_better in metrics:
        va = res_a[key]; vb = res_b[key]
        sa = f"{va*100:.1f}%" if key in ("hit_rate","land_rate") else f"{va:.2f}"
        sb = f"{vb*100:.1f}%" if key in ("hit_rate","land_rate") else f"{vb:.2f}"
        if higher_better:
            winner = "A ✅" if va > vb else "B ✅" if vb > va else "Tie"
        else:
            winner = "A ✅" if va < vb else "B ✅" if vb < va else "Tie"
        print(f"{label:<22} {sa:>12} {sb:>12} {winner:>8}")
    print(f"{'='*62}\n")
    return res_a, res_b


# ─────────────────────────────────────────────────────────────
# Eval tất cả checkpoint
# ─────────────────────────────────────────────────────────────

def eval_all_checkpoints(save_dir, env_cfg, sac_params,
                          n_episodes=20, render=False, hit_wait_sec=2.0):
    ckpts = sorted([f for f in os.listdir(save_dir) if f.endswith(".pth")])
    if not ckpts:
        print(f"[Eval] Không tìm thấy checkpoint trong {save_dir}")
        return

    print(f"\n{'='*70}")
    print(f"Evaluating ALL checkpoints in {save_dir}  ({len(ckpts)} files)")
    print(f"{'='*70}")
    print(f"{'Checkpoint':<30} {'Reward':>10} {'Hit%':>8} {'Land%':>8}")
    print(f"{'-'*60}")

    all_results = []
    for ckpt in ckpts:
        path = os.path.join(save_dir, ckpt)
        res  = evaluate_checkpoint(path, env_cfg, sac_params,
                                    n_episodes=n_episodes, render=render,
                                    hit_wait_sec=hit_wait_sec, verbose=False)
        all_results.append((ckpt, res))
        print(f"{ckpt:<30} {res['mean_reward']:>+10.2f}"
              f" {res['hit_rate']*100:>7.1f}%"
              f" {res['land_rate']*100:>7.1f}%")

    best = max(all_results, key=lambda x: x[1]["mean_reward"])
    print(f"\n★ Best: {best[0]}"
          f"  reward={best[1]['mean_reward']:+.2f}"
          f"  hit={best[1]['hit_rate']*100:.1f}%")
    print(f"{'='*70}\n")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ROBOSAC agent")
    p.add_argument("--checkpoint",   type=str,   default="checkpoints/best.pth")
    p.add_argument("--compare",      type=str,   default=None)
    p.add_argument("--episodes",     type=int,   default=50)
    p.add_argument("--render",       action="store_true")
    p.add_argument("--render_speed", type=float, default=6.0)
    p.add_argument("--alpha",        type=float, default=0.0)
    p.add_argument("--hit_wait",     type=float, default=2.0,
                   help="Giây chờ sau khi hit trước khi chuyển episode (default 2.0)")
    p.add_argument("--all",          action="store_true")
    p.add_argument("--save_dir",     type=str,   default="checkpoints/")
    return p.parse_args()


if __name__ == "__main__":
    args               = parse_args()
    env_cfg, sac_cfg   = load_configs()
    sac_params         = extract_sac_params(sac_cfg)

    if args.all:
        eval_all_checkpoints(
            save_dir=args.save_dir,
            env_cfg=env_cfg, sac_params=sac_params,
            n_episodes=args.episodes, render=args.render,
            hit_wait_sec=args.hit_wait,
        )
    elif args.compare:
        compare_checkpoints(
            ckpt_a=args.checkpoint, ckpt_b=args.compare,
            env_cfg=env_cfg, sac_params=sac_params,
            n_episodes=args.episodes, render=args.render,
            hit_wait_sec=args.hit_wait,
        )
    else:
        evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            env_cfg=env_cfg, sac_params=sac_params,
            n_episodes=args.episodes, render=args.render,
            render_speed=args.render_speed, alpha=args.alpha,
            hit_wait_sec=args.hit_wait, verbose=True,
        )