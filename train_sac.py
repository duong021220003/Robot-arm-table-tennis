


# """
# train_sac.py — Curriculum Learning
# ====================================
# Curriculum schedule:
#   Phase 1 [0 → curriculum_steps]:
#     alpha = 1.0 → 0.3   Robot đi theo IK, SAC học residual nhỏ
#   Phase 2 [curriculum_steps → 2*curriculum_steps]:
#     alpha = 0.3 → 0.0   SAC dần tự kiểm soát hoàn toàn
#   Phase 3 [> 2*curriculum_steps]:
#     alpha = 0.0          SAC full control

# Cách chạy:
#   python train_sac.py
#   python train_sac.py --render
#   python train_sac.py --checkpoint checkpoints/best.pth
#   python train_sac.py --eval --checkpoint checkpoints/best.pth
# """

# import os
# import time
# import argparse
# import yaml
# import numpy as np
# import torch
# from collections import deque

# from envs.env             import TableTennisEnv
# from agents.sac_agents     import SACAgent
# from agents.replay_buffer import ReplayBuffer


# def load_configs():
#     with open("configs/env_config.yaml") as f:
#         env_cfg = yaml.safe_load(f)
#     with open("configs/sac_config.yaml") as f:
#         sac_cfg = yaml.safe_load(f)
#     return env_cfg, sac_cfg


# def extract_sac_params(sac_cfg):
#     lr  = sac_cfg.get("learning_rate", {})
#     sac = sac_cfg.get("sac", {})
#     return {
#         "actor_lr":         lr.get("actor",  3e-4),
#         "critic_lr":        lr.get("critic", 3e-4),
#         "alpha_lr":         lr.get("alpha",  3e-4),
#         "gamma":            sac.get("gamma", 0.99),
#         "tau":              sac.get("tau",   0.005),
#         "grad_clip_critic": sac.get("grad_clip_critic", 5.0),
#         "grad_clip_actor":  sac.get("grad_clip_actor",  None),
#     }


# def extract_train_params(sac_cfg):
#     t = sac_cfg.get("training", {})
#     return {
#         "total_timesteps":  t.get("total_timesteps",  2_000_000),
#         "warmup_steps":     t.get("warmup_steps",     1_000),
#         "batch_size":       t.get("batch_size",       256),
#         "updates_per_step": t.get("updates_per_step", 1),
#         "eval_freq":        t.get("eval_freq",        10_000),
#         "eval_episodes":    t.get("eval_episodes",    10),
#         # curriculum
#         "curriculum_steps": t.get("curriculum_steps", 300_000),
#         "alpha_start":      t.get("alpha_start",      1.0),
#         "alpha_mid":        t.get("alpha_mid",        0.3),
#         "alpha_end":        t.get("alpha_end",        0.0),
#     }


# def extract_buffer_params(sac_cfg):
#     b = sac_cfg.get("buffer", sac_cfg.get("replay_buffer", {}))
#     return {"capacity": b.get("capacity", 1_000_000),
#             "normalize_obs": b.get("normalize_obs", False)}


# def extract_log_params(sac_cfg):
#     lg = sac_cfg.get("logging",    {})
#     ck = sac_cfg.get("checkpoint", {})
#     return {
#         "use_tensorboard": lg.get("use_tensorboard", True),
#         "log_dir":         lg.get("log_dir",   "runs/"),
#         "save_dir":        ck.get("save_dir",  "checkpoints/"),
#         "save_freq":       ck.get("save_freq", 50_000),
#         "keep_last_n":     ck.get("keep_last_n", 5),
#     }


# def get_curriculum_alpha(step, curriculum_steps, alpha_start, alpha_mid, alpha_end):
#     """
#     Tính curriculum alpha tại bước hiện tại.

#     Phase 1 [0, curriculum_steps]:        alpha_start → alpha_mid  (linear)
#     Phase 2 [curriculum_steps, 2*cur..]: alpha_mid   → alpha_end   (linear)
#     Phase 3 [> 2*curriculum_steps]:      alpha_end   (constant)
#     """
#     if step <= curriculum_steps:
#         t = step / max(curriculum_steps, 1)
#         return alpha_start + t * (alpha_mid - alpha_start)
#     elif step <= 2 * curriculum_steps:
#         t = (step - curriculum_steps) / max(curriculum_steps, 1)
#         return alpha_mid + t * (alpha_end - alpha_mid)
#     else:
#         return alpha_end


# def make_env(env_cfg, render=False):
#     return TableTennisEnv(
#         urdf_path=env_cfg["robot"]["urdf_path"],
#         render_mode="human" if render else None,
#         max_episode_steps=env_cfg["episode"]["max_steps"],
#     )


# def evaluate(agent, env_cfg, n_episodes=10, render=False):
#     env = make_env(env_cfg, render=render)
#     env.curriculum_alpha = 0.0   # eval với full SAC
#     total_reward = 0.0
#     hit_count    = 0

#     for ep in range(n_episodes):
#         obs, _ = env.reset()
#         ep_reward, done = 0.0, False
#         while not done:
#             action = agent.select_action(obs, evaluate=True)
#             obs, reward, terminated, truncated, info = env.step(action)
#             ep_reward += reward
#             done = terminated or truncated
#         total_reward += ep_reward
#         if info.get("hit_occurred", False):
#             hit_count += 1
#         print(f"  eval ep {ep+1}/{n_episodes}  "
#               f"reward={ep_reward:+.2f}  "
#               f"hit={'✓' if info.get('hit_occurred') else '✗'}")

#     env.close()
#     return {"mean_reward": total_reward / n_episodes,
#             "hit_rate":    hit_count    / n_episodes}


# def train(args):
#     env_cfg, sac_cfg = load_configs()
#     sac_params   = extract_sac_params(sac_cfg)
#     train_params = extract_train_params(sac_cfg)
#     buf_params   = extract_buffer_params(sac_cfg)
#     log_params   = extract_log_params(sac_cfg)

#     raw_device = sac_cfg.get("device", "auto")
#     device = ("cuda" if torch.cuda.is_available() else "cpu") \
#              if raw_device == "auto" else raw_device

#     seed = sac_cfg.get("seed", 42)
#     np.random.seed(seed); torch.manual_seed(seed)

#     print(f"[Train] device={device}  seed={seed}")
#     print(f"[Train] sac_params={sac_params}")
#     print(f"[Train] Curriculum: {train_params['curriculum_steps']} steps  "
#           f"α: {train_params['alpha_start']}→{train_params['alpha_mid']}"
#           f"→{train_params['alpha_end']}")

#     # ── Phase 1: Warmup không render ─────────────────────────
#     print("\n[Train] Phase 1 — Warmup (no render) ...")
#     env = make_env(env_cfg, render=False)
#     obs_dim    = env.observation_space.shape[0]
#     action_dim = env.action_space.shape[0]
#     print(f"[Train] obs_dim={obs_dim}  action_dim={action_dim}")

#     replay_buffer = ReplayBuffer(
#         state_dim=obs_dim, action_dim=action_dim,
#         capacity=buf_params["capacity"],
#         normalize_obs=buf_params["normalize_obs"])
#     agent = SACAgent(obs_dim, action_dim, sac_params, device)

#     start_step  = 0
#     best_reward = -np.inf
#     if args.checkpoint:
#         agent.load(args.checkpoint)
#         try:
#             start_step = int(os.path.basename(args.checkpoint)
#                              .replace("sac_step_", "").replace(".pth", ""))
#         except ValueError:
#             pass
#         print(f"[Train] Resumed from step {start_step}")

#     writer = None
#     if log_params["use_tensorboard"]:
#         try:
#             from torch.utils.tensorboard import SummaryWriter
#             writer = SummaryWriter(os.path.join(
#                 log_params["log_dir"],
#                 f"sac_curriculum_{time.strftime('%Y%m%d_%H%M%S')}"))
#             print(f"[Train] TensorBoard → {log_params['log_dir']}")
#         except ImportError:
#             print("[Train] tensorboard not installed.")

#     os.makedirs(log_params["save_dir"], exist_ok=True)

#     total_steps      = train_params["total_timesteps"]
#     warmup_steps     = train_params["warmup_steps"]
#     batch_size       = train_params["batch_size"]
#     updates_per_step = train_params["updates_per_step"]
#     eval_freq        = train_params["eval_freq"]
#     save_freq        = log_params["save_freq"]
#     cur_steps        = train_params["curriculum_steps"]
#     alpha_start      = train_params["alpha_start"]
#     alpha_mid        = train_params["alpha_mid"]
#     alpha_end        = train_params["alpha_end"]

#     ep_rewards = deque(maxlen=100)
#     ep_lengths = deque(maxlen=100)
#     ep_hits    = deque(maxlen=100)

#     # Set alpha ban đầu
#     alpha = get_curriculum_alpha(start_step, cur_steps,
#                                   alpha_start, alpha_mid, alpha_end)
#     env.curriculum_alpha = alpha

#     obs, _      = env.reset(seed=seed)
#     ep_reward   = 0.0
#     ep_length   = 0
#     ep_hit      = False
#     global_step = start_step
#     t_start     = time.time()
#     warmup_done = (global_step >= warmup_steps)

#     while global_step < total_steps:

#         # ── chuyển sang render sau warmup ────────────────────
#         if not warmup_done and global_step >= warmup_steps:
#             warmup_done = True
#             env.close()
#             print(f"\n[Train] Warmup done. Buffer: {len(replay_buffer)} samples")
#             if args.render:
#                 print("[Train] Switching to render mode ...")
#                 env = make_env(env_cfg, render=True)
#             else:
#                 env = make_env(env_cfg, render=False)
#             env.curriculum_alpha = alpha
#             obs, _ = env.reset()
#             ep_reward = ep_length = 0
#             ep_hit    = False

#         # ── cập nhật curriculum alpha ─────────────────────────
#         alpha = get_curriculum_alpha(global_step, cur_steps,
#                                       alpha_start, alpha_mid, alpha_end)
#         env.curriculum_alpha = alpha

#         # ── chọn action ───────────────────────────────────────
#         if not warmup_done:
#             action = env.action_space.sample()
#         else:
#             action = agent.select_action(obs)

#         next_obs, reward, terminated, truncated, info = env.step(action)
#         done = terminated or truncated

#         replay_buffer.add(obs, action, reward, next_obs, float(terminated))
#         obs        = next_obs
#         ep_reward += reward
#         ep_length += 1
#         global_step += 1

#         if info.get("hit_occurred", False):
#             ep_hit = True

#         # ── SAC update ────────────────────────────────────────
#         if warmup_done:
#             for _ in range(updates_per_step):
#                 metrics = agent.update(replay_buffer, batch_size)

#             if writer and metrics and global_step % 500 == 0:
#                 for k, v in metrics.items():
#                     writer.add_scalar(f"train/{k}", v, global_step)
#                 writer.add_scalar("train/curriculum_alpha", alpha, global_step)

#         # ── episode end ───────────────────────────────────────
#         if done:
#             ep_rewards.append(ep_reward)
#             ep_lengths.append(ep_length)
#             ep_hits.append(float(ep_hit))

#             if writer:
#                 writer.add_scalar("episode/reward",     ep_reward,     global_step)
#                 writer.add_scalar("episode/length",     ep_length,     global_step)
#                 writer.add_scalar("episode/hit",        float(ep_hit), global_step)
#                 writer.add_scalar("episode/alpha",      alpha,         global_step)

#             if warmup_done and len(ep_rewards) % 10 == 0:
#                 fps = (global_step - start_step) / max(time.time()-t_start, 1)
#                 phase = ("Phase1" if global_step < cur_steps else
#                          "Phase2" if global_step < 2*cur_steps else "Phase3")
#                 print(f"[{global_step:>8d}] "
#                       f"reward={np.mean(ep_rewards):+6.2f}  "
#                       f"hit={np.mean(ep_hits)*100:4.0f}%  "
#                       f"α={alpha:.2f}({phase})  "
#                       f"fps={fps:.0f}")

#             obs, _ = env.reset()
#             ep_reward = ep_length = 0
#             ep_hit    = False

#         # ── eval ─────────────────────────────────────────────
#         if warmup_done and global_step % eval_freq == 0:
#             print(f"\n[EVAL step={global_step}  α={alpha:.2f}] ...")
#             result = evaluate(agent, env_cfg, train_params["eval_episodes"])
#             mean_r = result["mean_reward"]
#             print(f"[EVAL] mean_reward={mean_r:+.3f}  "
#                   f"hit_rate={result['hit_rate']*100:.0f}%\n")
#             if writer:
#                 writer.add_scalar("eval/mean_reward", mean_r, global_step)
#                 writer.add_scalar("eval/hit_rate",    result["hit_rate"], global_step)
#             if mean_r > best_reward:
#                 best_reward = mean_r
#                 agent.save(os.path.join(log_params["save_dir"], "best.pth"))
#                 print(f"[Train] ★ New best {mean_r:+.3f}")

#         # ── checkpoint ────────────────────────────────────────
#         if warmup_done and global_step % save_freq == 0:
#             path = os.path.join(log_params["save_dir"],
#                                 f"sac_step_{global_step}.pth")
#             agent.save(path)
#             ckpts = sorted([f for f in os.listdir(log_params["save_dir"])
#                             if f.startswith("sac_step_") and f.endswith(".pth")])
#             for old in ckpts[:-log_params["keep_last_n"]]:
#                 os.remove(os.path.join(log_params["save_dir"], old))

#     print(f"\n[Train] Finished {total_steps} steps.")
#     agent.save(os.path.join(log_params["save_dir"], "final.pth"))
#     env.close()
#     if writer: writer.close()


# def eval_only(args):
#     env_cfg, sac_cfg = load_configs()
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     tmp    = make_env(env_cfg, render=False)
#     obs_dim, action_dim = (tmp.observation_space.shape[0],
#                            tmp.action_space.shape[0])
#     tmp.close()
#     agent = SACAgent(obs_dim, action_dim, extract_sac_params(sac_cfg), device)
#     agent.load(args.checkpoint)
#     result = evaluate(agent, env_cfg, n_episodes=20, render=args.render)
#     print(f"\n[Eval] mean_reward={result['mean_reward']:+.3f}  "
#           f"hit_rate={result['hit_rate']*100:.0f}%")


# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--checkpoint", type=str, default=None)
#     p.add_argument("--render",     action="store_true")
#     p.add_argument("--eval",       action="store_true")
#     args = p.parse_args()
#     if args.eval:
#         if not args.checkpoint:
#             raise ValueError("--eval requires --checkpoint")
#         eval_only(args)
#     else:
#         train(args)











"""
train_sac.py — Curriculum Learning + TensorBoard Loss Logging
=============================================================
Cách chạy:
  python train_sac.py                                  # train mới
  python train_sac.py --render                         # train có render
  python train_sac.py --checkpoint checkpoints/best.pth  # resume
  python train_sac.py --eval --checkpoint checkpoints/best.pth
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


def extract_train_params(sac_cfg):
    t = sac_cfg.get("training", {})
    return {
        "total_timesteps":  t.get("total_timesteps",  2_000_000),
        "warmup_steps":     t.get("warmup_steps",     1_000),
        "batch_size":       t.get("batch_size",       256),
        "updates_per_step": t.get("updates_per_step", 1),
        "eval_freq":        t.get("eval_freq",        10_000),
        "eval_episodes":    t.get("eval_episodes",    10),
        "curriculum_steps": t.get("curriculum_steps", 300_000),
        "alpha_start":      t.get("alpha_start",      1.0),
        "alpha_mid":        t.get("alpha_mid",        0.3),
        "alpha_end":        t.get("alpha_end",        0.0),
    }


def extract_buffer_params(sac_cfg):
    b = sac_cfg.get("buffer", sac_cfg.get("replay_buffer", {}))
    return {"capacity":      b.get("capacity",      1_000_000),
            "normalize_obs": b.get("normalize_obs", False)}


def extract_log_params(sac_cfg):
    lg = sac_cfg.get("logging",    {})
    ck = sac_cfg.get("checkpoint", {})
    return {
        "use_tensorboard": lg.get("use_tensorboard", True),
        "log_dir":         lg.get("log_dir",   "runs/"),
        "save_dir":        ck.get("save_dir",  "checkpoints/"),
        "save_freq":       ck.get("save_freq", 50_000),
        "keep_last_n":     ck.get("keep_last_n", 5),
    }


def get_curriculum_alpha(step, curriculum_steps,
                          alpha_start, alpha_mid, alpha_end):
    if step <= curriculum_steps:
        t = step / max(curriculum_steps, 1)
        return alpha_start + t * (alpha_mid - alpha_start)
    elif step <= 2 * curriculum_steps:
        t = (step - curriculum_steps) / max(curriculum_steps, 1)
        return alpha_mid + t * (alpha_end - alpha_mid)
    else:
        return alpha_end


def make_env(env_cfg, render=False):
    return TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode="human" if render else None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
    )


def evaluate(agent, env_cfg, n_episodes=10, render=False):
    env = make_env(env_cfg, render=render)
    env.curriculum_alpha = 0.0
    total_reward = 0.0
    hit_count    = 0

    for ep in range(n_episodes):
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
        print(f"  eval ep {ep+1}/{n_episodes}  "
              f"reward={ep_reward:+.2f}  "
              f"hit={'✓' if info.get('hit_occurred') else '✗'}")

    env.close()
    return {"mean_reward": total_reward / n_episodes,
            "hit_rate":    hit_count    / n_episodes}


def train(args):
    env_cfg, sac_cfg = load_configs()
    sac_params   = extract_sac_params(sac_cfg)
    train_params = extract_train_params(sac_cfg)
    buf_params   = extract_buffer_params(sac_cfg)
    log_params   = extract_log_params(sac_cfg)

    raw_device = sac_cfg.get("device", "auto")
    device = ("cuda" if torch.cuda.is_available() else "cpu") \
             if raw_device == "auto" else raw_device

    seed = sac_cfg.get("seed", 42)
    np.random.seed(seed); torch.manual_seed(seed)

    print(f"[Train] device={device}  seed={seed}")
    print(f"[Train] Curriculum: {train_params['curriculum_steps']} steps  "
          f"α: {train_params['alpha_start']}→{train_params['alpha_mid']}"
          f"→{train_params['alpha_end']}")

    env = make_env(env_cfg, render=False)
    obs_dim    = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    print(f"[Train] obs_dim={obs_dim}  action_dim={action_dim}")

    replay_buffer = ReplayBuffer(
        state_dim=obs_dim, action_dim=action_dim,
        capacity=buf_params["capacity"],
        normalize_obs=buf_params["normalize_obs"])
    agent = SACAgent(obs_dim, action_dim, sac_params, device)

    start_step  = 0
    best_reward = -np.inf

    if args.checkpoint:
        agent.load(args.checkpoint)
        try:
            start_step = int(os.path.basename(args.checkpoint)
                             .replace("sac_step_", "").replace(".pth", ""))
        except ValueError:
            pass
        print(f"[Train] Resumed from step {start_step}")

    # ── TensorBoard writer ────────────────────────────────────
    writer = None
    if log_params["use_tensorboard"]:
        try:
            from torch.utils.tensorboard import SummaryWriter
            run_name = f"sac_curriculum_{time.strftime('%Y%m%d_%H%M%S')}"
            writer = SummaryWriter(os.path.join(log_params["log_dir"], run_name))
            print(f"[Train] TensorBoard → {log_params['log_dir']}/{run_name}")
        except ImportError:
            print("[Train] tensorboard not installed — pip install tensorboard")

    os.makedirs(log_params["save_dir"], exist_ok=True)

    total_steps      = train_params["total_timesteps"]
    warmup_steps     = train_params["warmup_steps"]
    batch_size       = train_params["batch_size"]
    updates_per_step = train_params["updates_per_step"]
    eval_freq        = train_params["eval_freq"]
    save_freq        = log_params["save_freq"]
    cur_steps        = train_params["curriculum_steps"]
    alpha_start      = train_params["alpha_start"]
    alpha_mid        = train_params["alpha_mid"]
    alpha_end        = train_params["alpha_end"]

    ep_rewards = deque(maxlen=100)
    ep_lengths = deque(maxlen=100)
    ep_hits    = deque(maxlen=100)

    # ── running average cho loss (smooth hơn khi log) ────────
    loss_buf = {
        "critic_loss": deque(maxlen=50),
        "actor_loss":  deque(maxlen=50),
        "alpha_loss":  deque(maxlen=50),
        "alpha":       deque(maxlen=50),
    }

    alpha = get_curriculum_alpha(start_step, cur_steps,
                                  alpha_start, alpha_mid, alpha_end)
    env.curriculum_alpha = alpha

    obs, _      = env.reset(seed=seed)
    ep_reward   = 0.0
    ep_length   = 0
    ep_hit      = False
    global_step = start_step
    t_start     = time.time()
    warmup_done = (global_step >= warmup_steps)

    # ── LOG FREQ cho loss ─────────────────────────────────────
    LOSS_LOG_FREQ = 200   # log loss mỗi 200 steps (dày hơn)

    while global_step < total_steps:

        # chuyển sang render sau warmup
        if not warmup_done and global_step >= warmup_steps:
            warmup_done = True
            env.close()
            print(f"\n[Train] Warmup done. Buffer: {len(replay_buffer)}")
            env = make_env(env_cfg, render=args.render)
            env.curriculum_alpha = alpha
            obs, _ = env.reset()
            ep_reward = ep_length = 0
            ep_hit = False

        # cập nhật curriculum alpha
        alpha = get_curriculum_alpha(global_step, cur_steps,
                                      alpha_start, alpha_mid, alpha_end)
        env.curriculum_alpha = alpha

        # chọn action
        if not warmup_done:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        replay_buffer.add(obs, action, reward, next_obs, float(terminated))
        obs        = next_obs
        ep_reward += reward
        ep_length += 1
        global_step += 1

        if info.get("hit_occurred", False):
            ep_hit = True

        # ── SAC update + log loss ─────────────────────────────
        if warmup_done:
            for _ in range(updates_per_step):
                metrics = agent.update(replay_buffer, batch_size)

            # tích lũy vào buffer
            if metrics:
                for k in loss_buf:
                    if k in metrics:
                        loss_buf[k].append(metrics[k])

            # log mỗi LOSS_LOG_FREQ steps
            if writer and metrics and global_step % LOSS_LOG_FREQ == 0:

                # ── Loss charts ──────────────────────────────
                if loss_buf["critic_loss"]:
                    writer.add_scalar(
                        "loss/critic",
                        np.mean(loss_buf["critic_loss"]),
                        global_step)

                if loss_buf["actor_loss"]:
                    writer.add_scalar(
                        "loss/actor",
                        np.mean(loss_buf["actor_loss"]),
                        global_step)

                if loss_buf["alpha_loss"]:
                    writer.add_scalar(
                        "loss/alpha_loss",
                        np.mean(loss_buf["alpha_loss"]),
                        global_step)

                if loss_buf["alpha"]:
                    writer.add_scalar(
                        "loss/alpha_temperature",
                        np.mean(loss_buf["alpha"]),
                        global_step)

                # ── Curriculum alpha ──────────────────────────
                writer.add_scalar(
                    "train/curriculum_alpha", alpha, global_step)

        # ── episode end ───────────────────────────────────────
        if done:
            ep_rewards.append(ep_reward)
            ep_lengths.append(ep_length)
            ep_hits.append(float(ep_hit))

            if writer:
                writer.add_scalar("episode/reward",     ep_reward,     global_step)
                writer.add_scalar("episode/length",     ep_length,     global_step)
                writer.add_scalar("episode/hit",        float(ep_hit), global_step)
                writer.add_scalar("episode/alpha",      alpha,         global_step)

            if warmup_done and len(ep_rewards) % 10 == 0:
                fps = (global_step - start_step) / max(time.time()-t_start, 1)
                phase = ("Phase1" if global_step < cur_steps else
                         "Phase2" if global_step < 2*cur_steps else "Phase3")
                print(f"[{global_step:>8d}] "
                      f"reward={np.mean(ep_rewards):+6.2f}  "
                      f"hit= {np.mean(ep_hits)*100:2.0f}%  "
                      f"α={alpha:.2f}({phase})  "
                      f"fps={fps:.0f}")

            obs, _ = env.reset()
            ep_reward = ep_length = 0
            ep_hit = False

        # ── eval ─────────────────────────────────────────────
        if warmup_done and global_step % eval_freq == 0:
            print(f"\n[EVAL step={global_step}  α={alpha:.2f}] ...")
            result  = evaluate(agent, env_cfg, train_params["eval_episodes"])
            mean_r  = result["mean_reward"]
            print(f"[EVAL] mean_reward={mean_r:+.3f}  "
                  f"hit_rate={result['hit_rate']*100:.0f}%\n")
            if writer:
                writer.add_scalar("eval/mean_reward", mean_r,              global_step)
                writer.add_scalar("eval/hit_rate",    result["hit_rate"],   global_step)
            if mean_r > best_reward:
                best_reward = mean_r
                agent.save(os.path.join(log_params["save_dir"], "best.pth"))
                print(f"[Train] ★ New best {mean_r:+.3f}")

        # ── checkpoint ────────────────────────────────────────
        if warmup_done and global_step % save_freq == 0:
            path = os.path.join(log_params["save_dir"],
                                f"sac_step_{global_step}.pth")
            agent.save(path)
            ckpts = sorted([f for f in os.listdir(log_params["save_dir"])
                            if f.startswith("sac_step_") and f.endswith(".pth")])
            for old in ckpts[:-log_params["keep_last_n"]]:
                os.remove(os.path.join(log_params["save_dir"], old))

    print(f"\n[Train] Finished {total_steps} steps.")
    agent.save(os.path.join(log_params["save_dir"], "final.pth"))
    env.close()
    if writer:
        writer.close()


def eval_only(args):
    env_cfg, sac_cfg = load_configs()
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    tmp     = make_env(env_cfg, render=False)
    obs_dim, action_dim = (tmp.observation_space.shape[0],
                            tmp.action_space.shape[0])
    tmp.close()
    agent = SACAgent(obs_dim, action_dim, extract_sac_params(sac_cfg), device)
    agent.load(args.checkpoint)
    result = evaluate(agent, env_cfg, n_episodes=20, render=args.render)
    print(f"\n[Eval] mean_reward={result['mean_reward']:+.3f}  "
          f"hit_rate={result['hit_rate']*100:.0f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--render",     action="store_true")
    p.add_argument("--eval",       action="store_true")
    args = p.parse_args()
    if args.eval:
        if not args.checkpoint:
            raise ValueError("--eval requires --checkpoint")
        eval_only(args)
    else:
        train(args)