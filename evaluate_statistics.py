"""
evaluate_statistics.py
======================
Đánh giá thống kê đầy đủ: Mean, SD, 95% Confidence Interval.

Chạy:
  python evaluate_statistics.py --checkpoint checkpoints/best.pth
  python evaluate_statistics.py --checkpoint checkpoints/best.pth --episodes 200
"""

import argparse
import yaml
import numpy as np
import torch
from scipy import stats

from envs.env          import TableTennisEnv
from agents.sac_agents import SACAgent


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


def confidence_interval_95(data):
    """Tính 95% CI dùng t-distribution (phù hợp mẫu nhỏ)."""
    n    = len(data)
    mean = np.mean(data)
    se   = stats.sem(data)          # standard error
    ci   = se * stats.t.ppf(0.975, df=n-1)   # t critical value
    return mean, np.std(data, ddof=1), ci


def evaluate_statistics(checkpoint_path, env_cfg, sac_params,
                         n_episodes=100, hit_wait_sec=2.0):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode=None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
    )
    env.curriculum_alpha = 0.0
    hit_wait_steps = int(hit_wait_sec / env.control_dt)

    obs_dim    = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = SACAgent(obs_dim, action_dim, sac_params, device)
    agent.load(checkpoint_path)

    rewards      = []
    hits         = []
    lands        = []
    lengths      = []
    time_to_hits = []

    print(f"\n{'='*60}")
    print(f"Statistical Evaluation — {n_episodes} episodes")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*60}")

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_length = 0
        ep_hit    = False
        ep_land   = False
        ep_t2hit  = None
        hit_step  = None
        done      = False

        while not done:
            action = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_length += 1

            if info.get("hit_occurred", False) and not ep_hit:
                ep_hit   = True
                hit_step = ep_length
                ep_t2hit = info.get("time_to_hit", None)

            if ep_hit and (ep_length - hit_step) >= hit_wait_steps:
                break

            done = terminated or truncated

        if hasattr(env, "reward_fn") and env.reward_fn is not None:
            ep_land = env.reward_fn._land_done

        rewards.append(ep_reward)
        hits.append(float(ep_hit))
        lands.append(float(ep_land))
        lengths.append(ep_length)
        if ep_t2hit is not None:
            time_to_hits.append(ep_t2hit)

        if (ep + 1) % 20 == 0:
            print(f"  Progress: {ep+1}/{n_episodes}  "
                  f"hit={np.mean(hits)*100:.1f}%  "
                  f"land={np.mean(lands)*100:.1f}%")

    env.close()

    # ── Tính thống kê ────────────────────────────────────────
    r_mean, r_sd, r_ci = confidence_interval_95(rewards)
    h_mean, h_sd, h_ci = confidence_interval_95(hits)
    l_mean, l_sd, l_ci = confidence_interval_95(lands)
    ln_mean,ln_sd,ln_ci= confidence_interval_95(lengths)

    t2h_arr = np.array(time_to_hits) if time_to_hits else np.array([0.0])
    t_mean, t_sd, t_ci = confidence_interval_95(t2h_arr)

    print(f"\n{'='*60}")
    print(f"STATISTICAL RESULTS (n={n_episodes}, 95% CI)")
    print(f"{'='*60}")
    print(f"\n{'Metric':<22} {'Mean':>10} {'SD':>10} {'95% CI':>16}")
    print(f"{'-'*60}")
    print(f"{'Reward':<22} {r_mean:>10.2f} {r_sd:>10.2f} "
          f"  [{r_mean-r_ci:.2f}, {r_mean+r_ci:.2f}]")
    print(f"{'Hit Rate (%)':<22} {h_mean*100:>10.2f} {h_sd*100:>10.2f} "
          f"  [{(h_mean-h_ci)*100:.2f}%, {(h_mean+h_ci)*100:.2f}%]")
    print(f"{'Land Rate (%)':<22} {l_mean*100:>10.2f} {l_sd*100:>10.2f} "
          f"  [{(l_mean-l_ci)*100:.2f}%, {(l_mean+l_ci)*100:.2f}%]")
    print(f"{'Episode Length':<22} {ln_mean:>10.1f} {ln_sd:>10.1f} "
          f"  [{ln_mean-ln_ci:.1f}, {ln_mean+ln_ci:.1f}]")
    if time_to_hits:
        print(f"{'T2Hit (s)':<22} {t_mean:>10.4f} {t_sd:>10.4f} "
              f"  [{t_mean-t_ci:.4f}, {t_mean+t_ci:.4f}]")

    print(f"\n{'='*60}")
    print(f"Min reward : {np.min(rewards):.2f}")
    print(f"Max reward : {np.max(rewards):.2f}")
    print(f"Median reward: {np.median(rewards):.2f}")
    print(f"{'='*60}")

    # ── Normality test (Shapiro-Wilk) ────────────────────────
    if n_episodes >= 20:
        sample = np.array(rewards[:50])   # Shapiro tối đa 50 samples
        stat, p = stats.shapiro(sample)
        print(f"\nShapiro-Wilk normality test (reward, n≤50):")
        print(f"  W={stat:.4f},  p={p:.4f}  "
              f"→ {'normal' if p>0.05 else 'non-normal'} distribution")

    return {
        "reward":   (r_mean, r_sd, r_ci),
        "hit_rate": (h_mean, h_sd, h_ci),
        "land_rate":(l_mean, l_sd, l_ci),
        "length":   (ln_mean,ln_sd,ln_ci),
        "t2hit":    (t_mean, t_sd, t_ci) if time_to_hits else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str,
                   default="checkpoints/best.pth")
    p.add_argument("--episodes",   type=int, default=100)
    p.add_argument("--hit_wait",   type=float, default=2.0)
    args = p.parse_args()

    env_cfg, sac_cfg = load_configs()
    sac_params = extract_sac_params(sac_cfg)

    evaluate_statistics(
        checkpoint_path=args.checkpoint,
        env_cfg=env_cfg,
        sac_params=sac_params,
        n_episodes=args.episodes,
        hit_wait_sec=args.hit_wait,
    )