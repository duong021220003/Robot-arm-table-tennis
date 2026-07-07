"""
debug_robot.py — Chẩn đoán tại sao robot không di chuyển
============================================================
Chạy:
  python debug_robot.py --checkpoint checkpoints/sac_step_450000.pth
"""

import argparse
import yaml
import numpy as np
import torch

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
        "actor_lr": lr.get("actor", 3e-4), "critic_lr": lr.get("critic", 3e-4),
        "alpha_lr": lr.get("alpha", 3e-4), "gamma": sac.get("gamma", 0.99),
        "tau": sac.get("tau", 0.005), "grad_clip_critic": 5.0,
        "grad_clip_actor": None,
    }


def main(checkpoint_path, n_episodes=3):
    env_cfg, sac_cfg = load_configs()
    sac_params = extract_sac_params(sac_cfg)
    device = "cpu"

    env = TableTennisEnv(
        urdf_path=env_cfg["robot"]["urdf_path"],
        render_mode=None,
        max_episode_steps=env_cfg["episode"]["max_steps"],
    )
    env.curriculum_alpha = 0.0

    obs_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent = SACAgent(obs_dim, action_dim, sac_params, device)
    agent.load(checkpoint_path)

    for ep in range(n_episodes):
        print(f"\n{'='*70}")
        print(f"EPISODE {ep+1}")
        print(f"{'='*70}")

        obs, info = env.reset()

        # ── CHECK 1: Hit point có tìm được không? ─────────────────
        print(f"[CHECK 1] Hit point selection:")
        print(f"  hit_point      = {env._hit_point}")
        print(f"  time_to_hit    = {env._time_to_hit:.3f}s")
        print(f"  ball_init_pos  = {env._ball_init_pos}")
        print(f"  ball_init_vel  = {env._ball_init_vel}")

        # Kiểm tra xem có dùng fallback không (fallback luôn = [0.5, 0, TABLE_TOP_Z+0.25])
        is_fallback = np.allclose(env._hit_point, [0.5, 0., 0.38+0.25], atol=0.01)
        print(f"  Using fallback hit point? {'YES ⚠️' if is_fallback else 'NO (real hit point found)'}")

        # ── CHECK 2: IK có giải được không? ────────────────────────
        print(f"\n[CHECK 2] Swing IK solutions:")
        print(f"  pre_swing_ik = {env._pre_swing_ik}")
        print(f"  hit_ik       = {env._hit_point_ik}")
        print(f"  follow_ik    = {env._follow_ik}")

        home_pose = np.array([0.0, -0.5, 0.8, 0.0, 0.5, 0.0])
        ik_all_home = (np.allclose(env._pre_swing_ik, home_pose, atol=0.01) and
                       np.allclose(env._hit_point_ik, home_pose, atol=0.01) and
                       np.allclose(env._follow_ik,    home_pose, atol=0.01))
        print(f"  All 3 IK = HOME_POSE (IK FAILED)? {'YES ⚠️⚠️⚠️' if ik_all_home else 'NO (IK succeeded)'}")

        # ── CHECK 3: Robot có di chuyển trong step không? ──────────
        print(f"\n[CHECK 3] Robot movement trong 20 steps đầu:")
        print(f"  {'step':>4} {'tcp_pos':>30} {'action_norm':>12} {'ik_target_norm':>15}")

        tcp_positions = []
        for step in range(20):
            action = agent.select_action(obs, evaluate=True)
            action_norm = np.linalg.norm(action)

            ik_target = env._get_current_ik_target()
            ik_target_norm = np.linalg.norm(ik_target)

            obs, reward, terminated, truncated, info = env.step(action)
            tcp_pos = info.get("tcp_pos", env.robot.get_tcp_position())
            tcp_positions.append(tcp_pos.copy())

            print(f"  {step:>4} {str(np.round(tcp_pos,3)):>30} "
                  f"{action_norm:>12.4f} {ik_target_norm:>15.4f}")

            if terminated or truncated:
                break

        # ── CHECK 4: TCP có di chuyển thực sự không? ───────────────
        tcp_positions = np.array(tcp_positions)
        tcp_movement = np.linalg.norm(tcp_positions[-1] - tcp_positions[0])
        print(f"\n[CHECK 4] Tổng dịch chuyển TCP trong 20 steps: {tcp_movement:.4f} m")
        print(f"  {'ROBOT KHÔNG DI CHUYỂN ⚠️⚠️⚠️' if tcp_movement < 0.01 else 'Robot có di chuyển'}")

        # ── CHECK 5: Joint positions thực tế ────────────────────────
        jp, jv = env.robot.get_joint_states()
        print(f"\n[CHECK 5] Joint state hiện tại:")
        print(f"  joint_pos = {np.round(jp, 3)}")
        print(f"  joint_vel = {np.round(jv, 3)}")
        print(f"  HOME_POSE = {home_pose}")
        print(f"  Robot đang ở HOME_POSE? {'YES ⚠️' if np.allclose(jp, home_pose, atol=0.05) else 'NO'}")

    env.close()
    print(f"\n{'='*70}")
    print("CHẨN ĐOÁN HOÀN TẤT — xem các dòng có ⚠️ để biết vấn đề ở đâu")
    print(f"{'='*70}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--episodes",   type=int, default=3)
    args = p.parse_args()
    main(args.checkpoint, args.episodes)