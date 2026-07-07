
# import time
# from pathlib import Path
# from typing import Optional, Dict, Any, List

# import numpy as np
# import pybullet as p
# import pybullet_data
# import gymnasium as gym
# from gymnasium import spaces

# from envs.ball   import Ball
# from envs.robot  import Robot
# from envs.table  import Table
# from envs.reward import RewardFunction
# from planning.trajectory         import BallTrajectory
# from planning.hit_point_selector import HitPointSelector
# from planning.workspace          import WorkspaceChecker

# JOINT_POS_LIMITS = np.array([
#     [-np.pi,    np.pi   ],
#     [-1.91986,  1.91986 ],
#     [-3.05433,  1.309   ],
#     [-np.pi,    np.pi   ],
#     [-2.18166,  2.0944  ],
#     [-2*np.pi,  2*np.pi ],
# ], dtype=np.float32)

# JOINT_VEL_LIMITS = np.array([4.36, 4.36, 4.36, 5.58, 5.58, 7.33],
#                               dtype=np.float32)

# HOME_POSE      = np.array([0.0, -0.5, 0.8, 0.0, 0.5, 0.0], dtype=np.float32)
# ROBOT_BASE_POS = [0.0, 0.0, 0.0]
# TABLE_OFFSET_X = 1.62
# TABLE_NET_X    = 1.17
# TABLE_TOP_Z    = 0.38
# TABLE_X_MAX    = TABLE_OFFSET_X + 2.740 / 2

# BALL_Z_DEAD   =  0.0
# BALL_X_BEHIND = -1.5
# BALL_X_FAR    =  4.5
# BALL_Y_SIDE   =  2.5
# HIT_RADIUS    =  0.12
# MAX_RESIDUAL  =  0.8

# SWING_TIME      = 0.35
# APPROACH_OFFSET = 0.12
# FOLLOW_THROUGH  = 0.10


# class TableTennisEnv(gym.Env):
#     metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}
#     OBS_DIM    = 22
#     ACTION_DIM = 6

#     def __init__(
#         self,
#         urdf_path:         str   = "assets/robot.urdf",
#         render_mode:       Optional[str] = None,
#         sim_timestep:      float = 1.0 / 240.0,
#         control_hz:        float = 60.0,
#         max_episode_steps: int   = 500,
#         reward_cfg:        Optional[Dict] = None,
#         render_speed:      float = 8.0,
#     ):
#         super().__init__()
#         self.urdf_path    = str(Path(urdf_path).resolve())
#         self.render_mode  = render_mode
#         self.sim_dt       = sim_timestep
#         self.control_dt   = 1.0 / control_hz
#         self.sim_steps_per_ctrl = max(1, int(round(self.control_dt / self.sim_dt)))
#         self.max_episode_steps  = max_episode_steps
#         self.reward_cfg   = reward_cfg or {}
#         self.render_speed = max(0.1, render_speed)

#         self.curriculum_alpha: float = 0.7

#         obs_high = np.concatenate([
#             JOINT_POS_LIMITS[:, 1], JOINT_VEL_LIMITS,
#             np.array([5., 3., 3.]), np.array([20., 20., 20.]),
#             np.array([5., 3., 3.]), np.array([10.]),
#         ]).astype(np.float32)
#         obs_low     = -obs_high.copy()
#         obs_low[-1] = 0.0

#         self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
#         self.action_space      = spaces.Box(
#             low=-1.0, high=1.0, shape=(self.ACTION_DIM,), dtype=np.float32)

#         self._physics_client: Optional[int] = None
#         self.robot:  Optional[Robot] = None
#         self.table:  Optional[Table] = None
#         self._scene_ready: bool      = False
#         self.ball:     Optional[Ball]            = None
#         self.reward_fn: Optional[RewardFunction] = None

#         self._step_count      = 0
#         self._hit_point       = np.zeros(3, dtype=np.float32)
#         self._hit_point_ik    = HOME_POSE.copy()
#         self._pre_swing_ik    = HOME_POSE.copy()
#         self._follow_ik       = HOME_POSE.copy()
#         self._time_to_hit     = 0.0
#         self._hit_attempted   = False
#         self._ball_init_pos   = np.zeros(3, dtype=np.float32)
#         self._ball_init_vel   = np.zeros(3, dtype=np.float32)
#         self._tcp_pos_prev    = np.zeros(3, dtype=np.float32)

#         self._debug_ids:  List[int]        = []
#         self._ball_trail: List[np.ndarray] = []

#     # ══════════════════════════════════════════════════════════
#     # Scene management
#     # ══════════════════════════════════════════════════════════

#     def _connect(self):
#         if self._physics_client is not None:
#             return
#         mode = p.GUI if self.render_mode == "human" else p.DIRECT
#         self._physics_client = p.connect(mode)
#         p.setAdditionalSearchPath(pybullet_data.getDataPath(),
#                                   physicsClientId=self._physics_client)
#         p.setGravity(0, 0, -9.81, physicsClientId=self._physics_client)
#         p.setTimeStep(self.sim_dt, physicsClientId=self._physics_client)
#         if self.render_mode == "human":
#             p.setRealTimeSimulation(0, physicsClientId=self._physics_client)
#             p.resetDebugVisualizerCamera(
#                 cameraDistance=3.5, cameraYaw=50, cameraPitch=-30,
#                 cameraTargetPosition=[1.0, 0.0, 0.5],
#                 physicsClientId=self._physics_client)
#             for f in [p.COV_ENABLE_RGB_BUFFER_PREVIEW,
#                       p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
#                       p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW]:
#                 p.configureDebugVisualizer(f, 0,
#                                            physicsClientId=self._physics_client)

#     def _build_scene(self):
#         p.loadURDF("plane.urdf", physicsClientId=self._physics_client)
#         self.table = Table(self._physics_client,
#                            offset_x=TABLE_OFFSET_X, offset_y=0.0)
#         self.robot = Robot(urdf_path=self.urdf_path,
#                            physics_client=self._physics_client,
#                            home_pose=HOME_POSE, base_pos=ROBOT_BASE_POS)
#         self._scene_ready = True

#     def _disconnect(self):
#         if self._physics_client is not None:
#             try:
#                 p.disconnect(physicsClientId=self._physics_client)
#             except Exception:
#                 pass
#             self._physics_client = None
#             self._scene_ready    = False
#             self.robot = self.table = self.ball = None

#     # ══════════════════════════════════════════════════════════
#     # Swing IKs
#     # ══════════════════════════════════════════════════════════

#     def _compute_swing_iks(self, hit_point, ball_vel):
#         speed = np.linalg.norm(ball_vel)
#         approach_dir = (ball_vel / speed if speed > 0.1
#                         else np.array([-1., 0., 0.]))

#         pre_pos = hit_point + approach_dir * APPROACH_OFFSET
#         pre_pos[2] = np.clip(pre_pos[2], TABLE_TOP_Z+0.1, 1.6)

#         fol_pos = hit_point - approach_dir * FOLLOW_THROUGH
#         fol_pos[2] = np.clip(fol_pos[2], TABLE_TOP_Z+0.1, 1.6)

#         ik_pre = self.robot.compute_ik(pre_pos)
#         ik_hit = self.robot.compute_ik(hit_point)
#         ik_fol = self.robot.compute_ik(fol_pos)

#         self._pre_swing_ik = ik_pre if ik_pre is not None else HOME_POSE.copy()
#         self._hit_point_ik = ik_hit if ik_hit is not None else HOME_POSE.copy()
#         self._follow_ik    = ik_fol if ik_fol is not None else HOME_POSE.copy()

#     def _get_current_ik_target(self):
#         if self._time_to_hit > SWING_TIME:
#             return self._pre_swing_ik
#         else:
#             t = np.clip(1.0 - self._time_to_hit / SWING_TIME, 0.0, 1.0)
#             return (self._hit_point_ik*(1-t) + self._follow_ik*t
#                     ).astype(np.float32)

#     # ══════════════════════════════════════════════════════════
#     # Debug
#     # ══════════════════════════════════════════════════════════

#     def _clear_debug(self):
#         if self._physics_client is not None:
#             p.removeAllUserDebugItems(physicsClientId=self._physics_client)
#         self._debug_ids.clear()
#         self._ball_trail.clear()

#     def _draw_trajectory(self, traj_pos):
#         if self.render_mode != "human" or len(traj_pos) < 2:
#             return
#         bounced = False
#         for i in range(len(traj_pos) - 1):
#             if not bounced and traj_pos[i,2] > 0.40 >= traj_pos[i+1,2]:
#                 bounced = True
#             color = [1.0,0.55,0.0] if bounced else [1.0,1.0,0.0]
#             uid = p.addUserDebugLine(
#                 traj_pos[i].tolist(), traj_pos[i+1].tolist(),
#                 lineColorRGB=color, lineWidth=2.0, lifeTime=0,
#                 physicsClientId=self._physics_client)
#             self._debug_ids.append(uid)

#     def _draw_hit_point(self, hit_point, found):
#         if self.render_mode != "human":
#             return
#         color = [0.,1.,0.] if found else [1.,0.,0.]
#         c = hit_point.tolist(); r = 0.08
#         for axis in range(3):
#             a = c.copy(); b = c.copy()
#             a[axis] -= r; b[axis] += r
#             uid = p.addUserDebugLine(a, b, lineColorRGB=color,
#                                      lineWidth=3.0, lifeTime=0,
#                                      physicsClientId=self._physics_client)
#             self._debug_ids.append(uid)
#         for i in range(8):
#             a1=2*np.pi*i/8; a2=2*np.pi*(i+1)/8
#             p0=[c[0]+r*np.cos(a1),c[1]+r*np.sin(a1),c[2]]
#             p1=[c[0]+r*np.cos(a2),c[1]+r*np.sin(a2),c[2]]
#             uid = p.addUserDebugLine(p0, p1, lineColorRGB=color,
#                                      lineWidth=2.0, lifeTime=0,
#                                      physicsClientId=self._physics_client)
#             self._debug_ids.append(uid)
#         uid = p.addUserDebugText(
#             "HIT" if found else "FALLBACK",
#             [c[0],c[1],c[2]+0.15], textColorRGB=color,
#             textSize=1.2, lifeTime=0,
#             physicsClientId=self._physics_client)
#         self._debug_ids.append(uid)

#     def _draw_ball_trail(self, ball_pos):
#         if self.render_mode != "human":
#             return
#         self._ball_trail.append(ball_pos.copy())
#         if len(self._ball_trail) >= 2:
#             p.addUserDebugLine(
#                 self._ball_trail[-2].tolist(),
#                 self._ball_trail[-1].tolist(),
#                 #lineColorRGB=[1.,1.,1.], 
#                 lineColorRGB=[1.,0.,0.],
#                 lineWidth=2.5,
#                 lifeTime=5.0, physicsClientId=self._physics_client)

#     def _draw_tcp_to_hit(self, tcp_pos):
#         if self.render_mode != "human":
#             return
#         p.addUserDebugLine(tcp_pos.tolist(), self._hit_point.tolist(),
#                            lineColorRGB=[0.,1.,1.], lineWidth=1.5,
#                            lifeTime=self.control_dt*4,
#                            physicsClientId=self._physics_client)

#     def _draw_hud(self):
#         if self.render_mode != "human":
#             return
#         a = self.curriculum_alpha
#         sac_pct = int((1.0-a)*100)
#         phase = ("IK+SAC" if a > 0.5 else
#                  "Blending" if a > 0.05 else "SAC full")
#         swing = ("→ PRE-SWING" if self._time_to_hit > SWING_TIME
#                  else "⚡ SWINGING!")
#         color = ([1.,1.,0.] if a > 0.5 else
#                  [1.,0.6,0.] if a > 0.05 else [0.,1.,0.])
#         p.addUserDebugText(
#             f"α={a:.2f} SAC={sac_pct}% [{phase}]  {swing}",
#             [-0.5,0.,1.8], textColorRGB=color, textSize=1.0,
#             lifeTime=self.control_dt*6,
#             physicsClientId=self._physics_client)

#     # ══════════════════════════════════════════════════════════
#     # Gymnasium API
#     # ══════════════════════════════════════════════════════════

#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)
#         self._connect()
#         if not self._scene_ready:
#             self._build_scene()

#         # xóa TẤT CẢ debug visuals
#         self._clear_debug()

#         # reset robot về HOME
#         self.robot.reset()

#         # xóa bóng cũ, spawn bóng mới
#         if self.ball is not None:
#             try:
#                 p.removeBody(self.ball.body_id,
#                              physicsClientId=self._physics_client)
#             except Exception:
#                 pass

#         ball_pos0, ball_vel0 = self._sample_ball_launch()
#         self._ball_init_pos  = ball_pos0.copy()
#         self._ball_init_vel  = ball_vel0.copy()
#         self.ball = Ball(physics_client=self._physics_client,
#                          init_pos=ball_pos0, init_vel=ball_vel0)

#         # trajectory — dùng dt lớn để vẽ nhanh
#         traj_draw = BallTrajectory(dt=0.05, bounce=True)
#         traj_pos_d, _, _ = traj_draw.predict(ball_pos0, ball_vel0, t_max=3.0)
#         self._draw_trajectory(traj_pos_d)

#         # hit point selection — dt nhỏ để chính xác
#         traj_fine = BallTrajectory(dt=0.01, bounce=True)
#         traj_pos_f, traj_vel_f, traj_t_f = traj_fine.predict(
#             ball_pos0, ball_vel0, t_max=3.0)

#         ws  = WorkspaceChecker(self.robot)
#         sel = HitPointSelector(
#             trajectory_pos=traj_pos_f, trajectory_vel=traj_vel_f,
#             trajectory_t=traj_t_f, workspace_checker=ws,
#             robot=self.robot, current_joint_pos=HOME_POSE,
#             net_x=TABLE_NET_X)

#         result    = sel.select()
#         hit_found = result is not None

#         if hit_found:
#             self._hit_point   = np.array(result["position"], dtype=np.float32)
#             self._time_to_hit = float(result["time"])
#             hit_vel           = np.array(result["velocity"], dtype=np.float32)
#         else:
#             self._hit_point   = np.array([0.5, 0., TABLE_TOP_Z+0.25],
#                                           dtype=np.float32)
#             self._time_to_hit = 1.0
#             hit_vel           = ball_vel0.copy()

#         self._compute_swing_iks(self._hit_point, hit_vel)
#         self._draw_hit_point(self._hit_point, hit_found)

#         self._step_count    = 0
#         self._hit_attempted = False
#         self._tcp_pos_prev  = self.robot.get_tcp_position()

#         self.reward_fn = RewardFunction(
#             hit_point=self._hit_point,
#             net_x=TABLE_NET_X,
#             swing_time=SWING_TIME)

#         return self._get_obs(), self._get_info()

#     def step(self, action: np.ndarray):
#         assert self._physics_client is not None

#         ik_target = self._get_current_ik_target()
#         residual  = (1.0 - self.curriculum_alpha) * action * MAX_RESIDUAL
#         q_target  = np.clip(
#             ik_target + residual,
#             JOINT_POS_LIMITS[:, 0],
#             JOINT_POS_LIMITS[:, 1],
#         ).astype(np.float32)

#         self.robot.set_joint_positions(q_target)

#         # ── substep loop: apply aerodynamics mỗi step ────────
#         for _ in range(self.sim_steps_per_ctrl):
#             self.ball.apply_aerodynamics()   # drag + Magnus
#             p.stepSimulation(physicsClientId=self._physics_client)

#         if self.render_mode == "human":
#             time.sleep(self.control_dt / self.render_speed)

#         self._step_count  += 1
#         self._time_to_hit  = max(0.0, self._time_to_hit - self.control_dt)

#         joint_pos, joint_vel = self.robot.get_joint_states()
#         ball_pos,  ball_vel  = self.ball.get_state()
#         tcp_pos              = self.robot.get_tcp_position()

#         tcp_vel = (tcp_pos - self._tcp_pos_prev) / self.control_dt
#         self._tcp_pos_prev = tcp_pos.copy()

#         self._draw_ball_trail(ball_pos)
#         self._draw_tcp_to_hit(tcp_pos)
#         self._draw_hud()

#         hit_occurred = self._check_hit(tcp_pos, ball_pos)
#         if hit_occurred and not self._hit_attempted:
#             self._hit_attempted = True
#             if self.render_mode == "human":
#                 p.addUserDebugText("HIT!", tcp_pos.tolist(),
#                                    textColorRGB=[1.,1.,1.], textSize=2.5,
#                                    lifeTime=1.0,
#                                    physicsClientId=self._physics_client)

#         reward = self.reward_fn.compute(
#             joint_pos=joint_pos, joint_vel=joint_vel,
#             tcp_pos=tcp_pos, tcp_vel=tcp_vel,
#             ball_pos=ball_pos, ball_vel=ball_vel,
#             hit_occurred=hit_occurred, time_to_hit=self._time_to_hit,
#             action=action)

#         terminated = self._is_terminated(ball_pos)
#         truncated  = self._step_count >= self.max_episode_steps

#         return (self._get_obs(), reward, terminated, truncated,
#                 self._get_info(hit_occurred=hit_occurred,
#                                tcp_pos=tcp_pos, ball_pos=ball_pos))

#     def render(self):
#         if self.render_mode == "rgb_array":
#             return self._render_rgb()

#     def close(self):
#         self._disconnect()

#     # ══════════════════════════════════════════════════════════
#     # Helpers
#     # ══════════════════════════════════════════════════════════

#     def _get_obs(self):
#         jp, jv = self.robot.get_joint_states()
#         bp, bv = self.ball.get_state()
#         return np.concatenate([
#             jp.astype(np.float32), jv.astype(np.float32),
#             bp.astype(np.float32), bv.astype(np.float32),
#             self._hit_point,
#             np.array([self._time_to_hit], dtype=np.float32),
#         ])

#     def _get_info(self, **kwargs):
#         info = {"step": self._step_count,
#                 "hit_point": self._hit_point.copy(),
#                 "time_to_hit": self._time_to_hit,
#                 "hit_attempted": self._hit_attempted,
#                 "curriculum_alpha": self.curriculum_alpha}
#         info.update(kwargs)
#         return info

#     def _is_terminated(self, ball_pos):
#         if ball_pos[2] < BALL_Z_DEAD:      return True
#         if ball_pos[0] < BALL_X_BEHIND:    return True
#         if ball_pos[0] > BALL_X_FAR:       return True
#         if abs(ball_pos[1]) > BALL_Y_SIDE: return True
#         if self._hit_attempted and ball_pos[0] < ROBOT_BASE_POS[0] - 0.3:
#             return True
#         return False

#     def _check_hit(self, tcp_pos, ball_pos):
#         return float(np.linalg.norm(tcp_pos - ball_pos)) < HIT_RADIUS

#     def _sample_ball_launch(self):
#         rng = self.np_random
#         pos = np.array([rng.uniform(2.0, 2.8), 
#                         rng.uniform(-0.6, 0.6),
#                         rng.uniform(1.2, 1.8)], dtype=np.float32)
#         vel = np.array([rng.uniform(-6.5, -4.0),
#                         rng.uniform(-0.8, 0.8),
#                         rng.uniform(-3.5, -1.5)], dtype=np.float32)
#         return pos, vel

#     def _render_rgb(self):
#         w, h = 640, 480
#         vm = p.computeViewMatrixFromYawPitchRoll(
#             cameraTargetPosition=[1.,0.,0.5], distance=3.5,
#             yaw=50, pitch=-30, roll=0, upAxisIndex=2,
#             physicsClientId=self._physics_client)
#         pm = p.computeProjectionMatrixFOV(fov=60, aspect=w/h,
#             nearVal=0.1, farVal=10.0,
#             physicsClientId=self._physics_client)
#         _,_,rgb,_,_ = p.getCameraImage(w, h, vm, pm,
#             physicsClientId=self._physics_client)
#         return np.array(rgb, dtype=np.uint8)[:,:,:3]







# # """
# # envs/env.py — Curriculum Learning + Camera Sliders
# # ====================================================
# # Thay đổi:
# #   1. Xóa vẽ quỹ đạo và hit point (robot đã train tốt)
# #   2. Thêm slider chỉnh góc nhìn camera trong PyBullet GUI
# # """

# # import time
# # from pathlib import Path
# # from typing import Optional, Dict, Any, List

# # import numpy as np
# # import pybullet as p
# # import pybullet_data
# # import gymnasium as gym
# # from gymnasium import spaces

# # from envs.ball   import Ball
# # from envs.robot  import Robot
# # from envs.table  import Table
# # from envs.reward import RewardFunction
# # from planning.trajectory         import BallTrajectory
# # from planning.hit_point_selector import HitPointSelector
# # from planning.workspace          import WorkspaceChecker

# # JOINT_POS_LIMITS = np.array([
# #     [-np.pi,    np.pi   ],
# #     [-1.91986,  1.91986 ],
# #     [-3.05433,  1.309   ],
# #     [-np.pi,    np.pi   ],
# #     [-2.18166,  2.0944  ],
# #     [-2*np.pi,  2*np.pi ],
# # ], dtype=np.float32)

# # JOINT_VEL_LIMITS = np.array([4.36, 4.36, 4.36, 5.58, 5.58, 7.33],
# #                               dtype=np.float32)

# # HOME_POSE      = np.array([0.0, -0.5, 0.8, 0.0, 0.5, 0.0], dtype=np.float32)
# # ROBOT_BASE_POS = [0.0, 0.0, 0.0]
# # TABLE_OFFSET_X = 1.62
# # TABLE_NET_X    = 1.17
# # TABLE_TOP_Z    = 0.38
# # TABLE_X_MAX    = TABLE_OFFSET_X + 2.740 / 2

# # BALL_Z_DEAD   =  0.0
# # BALL_X_BEHIND = -1.5
# # BALL_X_FAR    =  4.5
# # BALL_Y_SIDE   =  2.5
# # HIT_RADIUS    =  0.12
# # MAX_RESIDUAL  =  0.8

# # SWING_TIME      = 0.35
# # APPROACH_OFFSET = 0.12
# # FOLLOW_THROUGH  = 0.10

# # # Camera defaults
# # CAM_DIST_DEFAULT  = 3.5
# # CAM_YAW_DEFAULT   = 50.0
# # CAM_PITCH_DEFAULT = -30.0
# # CAM_TARGET        = [1.0, 0.0, 0.5]


# # class TableTennisEnv(gym.Env):
# #     metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}
# #     OBS_DIM    = 22
# #     ACTION_DIM = 6

# #     def __init__(
# #         self,
# #         urdf_path:         str   = "assets/robot.urdf",
# #         render_mode:       Optional[str] = None,
# #         sim_timestep:      float = 1.0 / 240.0,
# #         control_hz:        float = 60.0,
# #         max_episode_steps: int   = 500,
# #         reward_cfg:        Optional[Dict] = None,
# #         render_speed:      float = 8.0,
# #     ):
# #         super().__init__()
# #         self.urdf_path    = str(Path(urdf_path).resolve())
# #         self.render_mode  = render_mode
# #         self.sim_dt       = sim_timestep
# #         self.control_dt   = 1.0 / control_hz
# #         self.sim_steps_per_ctrl = max(1, int(round(self.control_dt / self.sim_dt)))
# #         self.max_episode_steps  = max_episode_steps
# #         self.reward_cfg   = reward_cfg or {}
# #         self.render_speed = max(0.1, render_speed)

# #         self.curriculum_alpha: float = 0.7

# #         obs_high = np.concatenate([
# #             JOINT_POS_LIMITS[:, 1], JOINT_VEL_LIMITS,
# #             np.array([5., 3., 3.]), np.array([20., 20., 20.]),
# #             np.array([5., 3., 3.]), np.array([10.]),
# #         ]).astype(np.float32)
# #         obs_low     = -obs_high.copy()
# #         obs_low[-1] = 0.0

# #         self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
# #         self.action_space      = spaces.Box(
# #             low=-1.0, high=1.0, shape=(self.ACTION_DIM,), dtype=np.float32)

# #         self._physics_client: Optional[int] = None
# #         self.robot:  Optional[Robot] = None
# #         self.table:  Optional[Table] = None
# #         self._scene_ready: bool      = False
# #         self.ball:     Optional[Ball]            = None
# #         self.reward_fn: Optional[RewardFunction] = None

# #         # camera slider IDs
# #         self._slider_dist  = None
# #         self._slider_yaw   = None
# #         self._slider_pitch = None

# #         self._step_count      = 0
# #         self._hit_point       = np.zeros(3, dtype=np.float32)
# #         self._hit_point_ik    = HOME_POSE.copy()
# #         self._pre_swing_ik    = HOME_POSE.copy()
# #         self._follow_ik       = HOME_POSE.copy()
# #         self._time_to_hit     = 0.0
# #         self._hit_attempted   = False
# #         self._ball_init_pos   = np.zeros(3, dtype=np.float32)
# #         self._ball_init_vel   = np.zeros(3, dtype=np.float32)
# #         self._tcp_pos_prev    = np.zeros(3, dtype=np.float32)

# #         self._ball_trail: List[np.ndarray] = []

# #     # ══════════════════════════════════════════════════════════
# #     # Scene management
# #     # ══════════════════════════════════════════════════════════

# #     def _connect(self):
# #         if self._physics_client is not None:
# #             return
# #         mode = p.GUI if self.render_mode == "human" else p.DIRECT
# #         self._physics_client = p.connect(mode)
# #         p.setAdditionalSearchPath(pybullet_data.getDataPath(),
# #                                   physicsClientId=self._physics_client)
# #         p.setGravity(0, 0, -9.81, physicsClientId=self._physics_client)
# #         p.setTimeStep(self.sim_dt, physicsClientId=self._physics_client)

# #         if self.render_mode == "human":
# #             p.setRealTimeSimulation(0, physicsClientId=self._physics_client)
# #             p.resetDebugVisualizerCamera(
# #                 cameraDistance=CAM_DIST_DEFAULT,
# #                 cameraYaw=CAM_YAW_DEFAULT,
# #                 cameraPitch=CAM_PITCH_DEFAULT,
# #                 cameraTargetPosition=CAM_TARGET,
# #                 physicsClientId=self._physics_client)
# #             for f in [p.COV_ENABLE_RGB_BUFFER_PREVIEW,
# #                       p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
# #                       p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW]:
# #                 p.configureDebugVisualizer(f, 0,
# #                                            physicsClientId=self._physics_client)

# #             # ── Camera sliders ─────────────────────────────
# #             self._slider_dist = p.addUserDebugParameter(
# #                 "Cam Distance", 1.0, 8.0, CAM_DIST_DEFAULT,
# #                 physicsClientId=self._physics_client)
# #             self._slider_yaw = p.addUserDebugParameter(
# #                 "Cam Yaw", -180.0, 180.0, CAM_YAW_DEFAULT,
# #                 physicsClientId=self._physics_client)
# #             self._slider_pitch = p.addUserDebugParameter(
# #                 "Cam Pitch", -89.0, 0.0, CAM_PITCH_DEFAULT,
# #                 physicsClientId=self._physics_client)

# #     def _build_scene(self):
# #         p.loadURDF("plane.urdf", physicsClientId=self._physics_client)
# #         self.table = Table(self._physics_client,
# #                            offset_x=TABLE_OFFSET_X, offset_y=0.0)
# #         self.robot = Robot(urdf_path=self.urdf_path,
# #                            physics_client=self._physics_client,
# #                            home_pose=HOME_POSE, base_pos=ROBOT_BASE_POS)
# #         self._scene_ready = True

# #     def _disconnect(self):
# #         if self._physics_client is not None:
# #             try:
# #                 p.disconnect(physicsClientId=self._physics_client)
# #             except Exception:
# #                 pass
# #             self._physics_client = None
# #             self._scene_ready    = False
# #             self.robot = self.table = self.ball = None
# #             self._slider_dist = self._slider_yaw = self._slider_pitch = None

# #     def _update_camera(self):
# #         """Đọc slider và cập nhật góc nhìn camera mỗi step."""
# #         if self.render_mode != "human":
# #             return
# #         if self._slider_dist is None:
# #             return
# #         try:
# #             dist  = p.readUserDebugParameter(self._slider_dist,
# #                                               physicsClientId=self._physics_client)
# #             yaw   = p.readUserDebugParameter(self._slider_yaw,
# #                                               physicsClientId=self._physics_client)
# #             pitch = p.readUserDebugParameter(self._slider_pitch,
# #                                               physicsClientId=self._physics_client)
# #             p.resetDebugVisualizerCamera(
# #                 cameraDistance=dist,
# #                 cameraYaw=yaw,
# #                 cameraPitch=pitch,
# #                 cameraTargetPosition=CAM_TARGET,
# #                 physicsClientId=self._physics_client)
# #         except Exception:
# #             pass

# #     # ══════════════════════════════════════════════════════════
# #     # Swing IKs
# #     # ══════════════════════════════════════════════════════════

# #     def _compute_swing_iks(self, hit_point, ball_vel):
# #         speed = np.linalg.norm(ball_vel)
# #         approach_dir = (ball_vel / speed if speed > 0.1
# #                         else np.array([-1., 0., 0.]))

# #         pre_pos = hit_point + approach_dir * APPROACH_OFFSET
# #         pre_pos[2] = np.clip(pre_pos[2], TABLE_TOP_Z + 0.1, 1.6)

# #         fol_pos = hit_point - approach_dir * FOLLOW_THROUGH
# #         fol_pos[2] = np.clip(fol_pos[2], TABLE_TOP_Z + 0.1, 1.6)

# #         ik_pre = self.robot.compute_ik(pre_pos)
# #         ik_hit = self.robot.compute_ik(hit_point)
# #         ik_fol = self.robot.compute_ik(fol_pos)

# #         self._pre_swing_ik = ik_pre if ik_pre is not None else HOME_POSE.copy()
# #         self._hit_point_ik = ik_hit if ik_hit is not None else HOME_POSE.copy()
# #         self._follow_ik    = ik_fol if ik_fol is not None else HOME_POSE.copy()

# #     def _get_current_ik_target(self):
# #         if self._time_to_hit > SWING_TIME:
# #             return self._pre_swing_ik
# #         else:
# #             t = np.clip(1.0 - self._time_to_hit / SWING_TIME, 0.0, 1.0)
# #             return (self._hit_point_ik * (1 - t) + self._follow_ik * t
# #                     ).astype(np.float32)

# #     # ══════════════════════════════════════════════════════════
# #     # Debug (chỉ vết bóng + HUD, không vẽ trajectory)
# #     # ══════════════════════════════════════════════════════════

# #     def _clear_trail(self):
# #         self._ball_trail.clear()

# #     def _draw_ball_trail(self, ball_pos):
# #         if self.render_mode != "human":
# #             return
# #         self._ball_trail.append(ball_pos.copy())
# #         if len(self._ball_trail) >= 2:
# #             p.addUserDebugLine(
# #                 self._ball_trail[-2].tolist(),
# #                 self._ball_trail[-1].tolist(),
# #                 lineColorRGB=[1., 1., 1.], lineWidth=2.5,
# #                 lifeTime=3.0, physicsClientId=self._physics_client)

# #     def _draw_tcp_to_hit(self, tcp_pos):
# #         if self.render_mode != "human":
# #             return
# #         p.addUserDebugLine(
# #             tcp_pos.tolist(), self._hit_point.tolist(),
# #             lineColorRGB=[0., 1., 1.], lineWidth=1.5,
# #             lifeTime=self.control_dt * 4,
# #             physicsClientId=self._physics_client)

# #     def _draw_hud(self):
# #         if self.render_mode != "human":
# #             return
# #         a = self.curriculum_alpha
# #         sac_pct = int((1.0 - a) * 100)
# #         phase = ("IK+SAC" if a > 0.5 else
# #                  "Blending" if a > 0.05 else "SAC full")
# #         swing = ("PRE-SWING" if self._time_to_hit > SWING_TIME
# #                  else "SWINGING!")
# #         color = ([1., 1., 0.] if a > 0.5 else
# #                  [1., 0.6, 0.] if a > 0.05 else [0., 1., 0.])
# #         p.addUserDebugText(
# #             f"α={a:.2f} SAC={sac_pct}%  [{phase}]  {swing}",
# #             [-0.5, 0., 1.8], textColorRGB=color, textSize=1.0,
# #             lifeTime=self.control_dt * 6,
# #             physicsClientId=self._physics_client)

# #     # ══════════════════════════════════════════════════════════
# #     # Gymnasium API
# #     # ══════════════════════════════════════════════════════════

# #     def reset(self, seed=None, options=None):
# #         super().reset(seed=seed)
# #         self._connect()
# #         if not self._scene_ready:
# #             self._build_scene()

# #         # xóa debug items từ episode trước
# #         if self.render_mode == "human":
# #             p.removeAllUserDebugItems(physicsClientId=self._physics_client)
# #             # tạo lại sliders (bị xóa cùng debug items)
# #             self._slider_dist = p.addUserDebugParameter(
# #                 "Cam Distance", 1.0, 8.0, CAM_DIST_DEFAULT,
# #                 physicsClientId=self._physics_client)
# #             self._slider_yaw = p.addUserDebugParameter(
# #                 "Cam Yaw", -180.0, 180.0, CAM_YAW_DEFAULT,
# #                 physicsClientId=self._physics_client)
# #             self._slider_pitch = p.addUserDebugParameter(
# #                 "Cam Pitch", -89.0, 0.0, CAM_PITCH_DEFAULT,
# #                 physicsClientId=self._physics_client)

# #         self._clear_trail()
# #         self.robot.reset()

# #         # xóa bóng cũ, spawn bóng mới
# #         if self.ball is not None:
# #             try:
# #                 p.removeBody(self.ball.body_id,
# #                              physicsClientId=self._physics_client)
# #             except Exception:
# #                 pass

# #         ball_pos0, ball_vel0 = self._sample_ball_launch()
# #         self._ball_init_pos  = ball_pos0.copy()
# #         self._ball_init_vel  = ball_vel0.copy()
# #         self.ball = Ball(physics_client=self._physics_client,
# #                          init_pos=ball_pos0, init_vel=ball_vel0)

# #         # hit point selection (không vẽ trajectory)
# #         traj_fine = BallTrajectory(dt=0.01, bounce=True)
# #         traj_pos_f, traj_vel_f, traj_t_f = traj_fine.predict(
# #             ball_pos0, ball_vel0, t_max=3.0)

# #         ws  = WorkspaceChecker(self.robot)
# #         sel = HitPointSelector(
# #             trajectory_pos=traj_pos_f, trajectory_vel=traj_vel_f,
# #             trajectory_t=traj_t_f, workspace_checker=ws,
# #             robot=self.robot, current_joint_pos=HOME_POSE,
# #             net_x=TABLE_NET_X)

# #         result    = sel.select()
# #         hit_found = result is not None

# #         if hit_found:
# #             self._hit_point   = np.array(result["position"], dtype=np.float32)
# #             self._time_to_hit = float(result["time"])
# #             hit_vel           = np.array(result["velocity"], dtype=np.float32)
# #         else:
# #             self._hit_point   = np.array([0.5, 0., TABLE_TOP_Z + 0.25],
# #                                           dtype=np.float32)
# #             self._time_to_hit = 1.0
# #             hit_vel           = ball_vel0.copy()

# #         self._compute_swing_iks(self._hit_point, hit_vel)

# #         self._step_count    = 0
# #         self._hit_attempted = False
# #         self._tcp_pos_prev  = self.robot.get_tcp_position()

# #         self.reward_fn = RewardFunction(
# #             hit_point=self._hit_point,
# #             net_x=TABLE_NET_X,
# #             swing_time=SWING_TIME)

# #         return self._get_obs(), self._get_info()

# #     def step(self, action: np.ndarray):
# #         assert self._physics_client is not None

# #         # cập nhật góc nhìn camera từ slider
# #         self._update_camera()

# #         ik_target = self._get_current_ik_target()
# #         residual  = (1.0 - self.curriculum_alpha) * action * MAX_RESIDUAL
# #         q_target  = np.clip(
# #             ik_target + residual,
# #             JOINT_POS_LIMITS[:, 0],
# #             JOINT_POS_LIMITS[:, 1],
# #         ).astype(np.float32)

# #         self.robot.set_joint_positions(q_target)

# #         for _ in range(self.sim_steps_per_ctrl):
# #             self.ball.apply_aerodynamics()
# #             p.stepSimulation(physicsClientId=self._physics_client)

# #         if self.render_mode == "human":
# #             time.sleep(self.control_dt / self.render_speed)

# #         self._step_count  += 1
# #         self._time_to_hit  = max(0.0, self._time_to_hit - self.control_dt)

# #         joint_pos, joint_vel = self.robot.get_joint_states()
# #         ball_pos,  ball_vel  = self.ball.get_state()
# #         tcp_pos              = self.robot.get_tcp_position()

# #         tcp_vel = (tcp_pos - self._tcp_pos_prev) / self.control_dt
# #         self._tcp_pos_prev = tcp_pos.copy()

# #         # chỉ vẽ vết bóng + HUD, không vẽ trajectory
# #         self._draw_tcp_to_hit(tcp_pos)
# #         self._draw_hud()

# #         hit_occurred = self._check_hit(tcp_pos, ball_pos)
# #         if hit_occurred and not self._hit_attempted:
# #             self._hit_attempted = True
# #             if self.render_mode == "human":
# #                 p.addUserDebugText("HIT!", tcp_pos.tolist(),
# #                                    textColorRGB=[1., 1., 1.], textSize=2.5,
# #                                    lifeTime=1.0,
# #                                    physicsClientId=self._physics_client)

# #         reward = self.reward_fn.compute(
# #             joint_pos=joint_pos, joint_vel=joint_vel,
# #             tcp_pos=tcp_pos, tcp_vel=tcp_vel,
# #             ball_pos=ball_pos, ball_vel=ball_vel,
# #             hit_occurred=hit_occurred, time_to_hit=self._time_to_hit,
# #             action=action)

# #         terminated = self._is_terminated(ball_pos)
# #         truncated  = self._step_count >= self.max_episode_steps

# #         return (self._get_obs(), reward, terminated, truncated,
# #                 self._get_info(hit_occurred=hit_occurred,
# #                                tcp_pos=tcp_pos, ball_pos=ball_pos))

# #     def render(self):
# #         if self.render_mode == "rgb_array":
# #             return self._render_rgb()

# #     def close(self):
# #         self._disconnect()

# #     # ══════════════════════════════════════════════════════════
# #     # Helpers
# #     # ══════════════════════════════════════════════════════════

# #     def _get_obs(self):
# #         jp, jv = self.robot.get_joint_states()
# #         bp, bv = self.ball.get_state()
# #         return np.concatenate([
# #             jp.astype(np.float32), jv.astype(np.float32),
# #             bp.astype(np.float32), bv.astype(np.float32),
# #             self._hit_point,
# #             np.array([self._time_to_hit], dtype=np.float32),
# #         ])

# #     def _get_info(self, **kwargs):
# #         info = {"step": self._step_count,
# #                 "hit_point": self._hit_point.copy(),
# #                 "time_to_hit": self._time_to_hit,
# #                 "hit_attempted": self._hit_attempted,
# #                 "curriculum_alpha": self.curriculum_alpha}
# #         info.update(kwargs)
# #         return info

# #     def _is_terminated(self, ball_pos):
# #         if ball_pos[2] < BALL_Z_DEAD:      return True
# #         if ball_pos[0] < BALL_X_BEHIND:    return True
# #         if ball_pos[0] > BALL_X_FAR:       return True
# #         if abs(ball_pos[1]) > BALL_Y_SIDE: return True
# #         if self._hit_attempted and ball_pos[0] < ROBOT_BASE_POS[0] - 0.3:
# #             return True
# #         return False

# #     def _check_hit(self, tcp_pos, ball_pos):
# #         return float(np.linalg.norm(tcp_pos - ball_pos)) < HIT_RADIUS

# #     def _sample_ball_launch(self):
# #         rng = self.np_random
# #         pos = np.array([rng.uniform(2.0, 2.8),
# #                          rng.uniform(-0.4, 0.4),
# #                          rng.uniform(1.0, 1.5)], dtype=np.float32)
# #         vel = np.array([rng.uniform(-3.0, -2.0),
# #                          rng.uniform(-0.3,  0.3),
# #                          rng.uniform(-1.0,  0.0)], dtype=np.float32)
# #         return pos, vel

# #     def _render_rgb(self):
# #         w, h = 640, 480
# #         vm = p.computeViewMatrixFromYawPitchRoll(
# #             cameraTargetPosition=CAM_TARGET,
# #             distance=CAM_DIST_DEFAULT, yaw=CAM_YAW_DEFAULT,
# #             pitch=CAM_PITCH_DEFAULT, roll=0, upAxisIndex=2,
# #             physicsClientId=self._physics_client)
# #         pm = p.computeProjectionMatrixFOV(fov=60, aspect=w/h,
# #                                            nearVal=0.1, farVal=10.0,
# #                                            physicsClientId=self._physics_client)
# #         _, _, rgb, _, _ = p.getCameraImage(w, h, vm, pm,
# #                                             physicsClientId=self._physics_client)
# #         return np.array(rgb, dtype=np.uint8)[:, :, :3]


#TOT
















"""
envs/env.py — Curriculum Learning + Ablation Study Support
==============================================================
ablation_mode:
  "full"          — IK + Curriculum + Residual SAC (proposed, default)
  "no_curriculum" — IK + Residual SAC, alpha cố định (set từ ngoài qua env.curriculum_alpha)
  "no_ik"         — Pure SAC: action điều khiển trực tiếp toàn bộ joint range
  "no_residual"   — Pure IK: bỏ qua action hoàn toàn, chỉ chạy theo q_ref
"""

import time
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np
import pybullet as p
import pybullet_data
import gymnasium as gym
from gymnasium import spaces

from envs.ball   import Ball
from envs.robot  import Robot
from envs.table  import Table
from envs.reward import RewardFunction
from planning.trajectory         import BallTrajectory
from planning.hit_point_selector import HitPointSelector
from planning.workspace          import WorkspaceChecker

JOINT_POS_LIMITS = np.array([
    [-np.pi,    np.pi   ],
    [-1.91986,  1.91986 ],
    [-3.05433,  1.309   ],
    [-np.pi,    np.pi   ],
    [-2.18166,  2.0944  ],
    [-2*np.pi,  2*np.pi ],
], dtype=np.float32)

JOINT_VEL_LIMITS = np.array([4.36, 4.36, 4.36, 5.58, 5.58, 7.33],
                              dtype=np.float32)

HOME_POSE      = np.array([0.0, -0.5, 0.8, 0.0, 0.5, 0.0], dtype=np.float32)
ROBOT_BASE_POS = [0.0, 0.0, 0.0]
TABLE_OFFSET_X = 1.62
TABLE_NET_X    = 1.17
TABLE_TOP_Z    = 0.38
TABLE_X_MAX    = TABLE_OFFSET_X + 2.740 / 2

BALL_Z_DEAD   =  0.0
BALL_X_BEHIND = -1.5
BALL_X_FAR    =  4.5
BALL_Y_SIDE   =  2.5
HIT_RADIUS    =  0.12
MAX_RESIDUAL  =  0.8

SWING_TIME      = 0.35
APPROACH_OFFSET = 0.12
FOLLOW_THROUGH  = 0.10

VALID_ABLATION_MODES = ("full", "no_curriculum", "no_ik", "no_residual")

# Camera defaults
CAM_DIST_DEFAULT  = 3.5
CAM_YAW_DEFAULT   = 50.0
CAM_PITCH_DEFAULT = -30.0
CAM_TARGET        = [1.0, 0.0, 0.5]


class TableTennisEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}
    OBS_DIM    = 22
    ACTION_DIM = 6

    def __init__(
        self,
        urdf_path:         str   = "assets/robot.urdf",
        render_mode:       Optional[str] = None,
        sim_timestep:      float = 1.0 / 240.0,
        control_hz:        float = 60.0,
        max_episode_steps: int   = 500,
        reward_cfg:        Optional[Dict] = None,
        render_speed:      float = 8.0,
        ablation_mode:      str   = "full",
    ):
        super().__init__()

        if ablation_mode not in VALID_ABLATION_MODES:
            raise ValueError(
                f"ablation_mode phải là một trong {VALID_ABLATION_MODES}, "
                f"nhận được: '{ablation_mode}'")
        self.ablation_mode = ablation_mode

        self.urdf_path    = str(Path(urdf_path).resolve())
        self.render_mode  = render_mode
        self.sim_dt       = sim_timestep
        self.control_dt   = 1.0 / control_hz
        self.sim_steps_per_ctrl = max(1, int(round(self.control_dt / self.sim_dt)))
        self.max_episode_steps  = max_episode_steps
        self.reward_cfg   = reward_cfg or {}
        self.render_speed = max(0.1, render_speed)

        # curriculum_alpha chỉ có hiệu lực với mode "full"/"no_curriculum"
        # "no_curriculum" thường được set = 0.0 từ bên ngoài (train_ablation.py)
        self.curriculum_alpha: float = 0.7

        obs_high = np.concatenate([
            JOINT_POS_LIMITS[:, 1], JOINT_VEL_LIMITS,
            np.array([5., 3., 3.]), np.array([20., 20., 20.]),
            np.array([5., 3., 3.]), np.array([10.]),
        ]).astype(np.float32)
        obs_low     = -obs_high.copy()
        obs_low[-1] = 0.0

        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
        self.action_space      = spaces.Box(
            low=-1.0, high=1.0, shape=(self.ACTION_DIM,), dtype=np.float32)

        self._physics_client: Optional[int] = None
        self.robot:  Optional[Robot] = None
        self.table:  Optional[Table] = None
        self._scene_ready: bool      = False
        self.ball:     Optional[Ball]            = None
        self.reward_fn: Optional[RewardFunction] = None

        self._slider_dist  = None
        self._slider_yaw   = None
        self._slider_pitch = None

        self._step_count      = 0
        self._hit_point       = np.zeros(3, dtype=np.float32)
        self._hit_point_ik    = HOME_POSE.copy()
        self._pre_swing_ik    = HOME_POSE.copy()
        self._follow_ik       = HOME_POSE.copy()
        self._time_to_hit     = 0.0
        self._hit_attempted   = False
        self._ball_init_pos   = np.zeros(3, dtype=np.float32)
        self._ball_init_vel   = np.zeros(3, dtype=np.float32)
        self._tcp_pos_prev    = np.zeros(3, dtype=np.float32)

    # ══════════════════════════════════════════════════════════
    # Scene management
    # ══════════════════════════════════════════════════════════

    def _connect(self):
        if self._physics_client is not None:
            return
        mode = p.GUI if self.render_mode == "human" else p.DIRECT
        self._physics_client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(),
                                  physicsClientId=self._physics_client)
        p.setGravity(0, 0, -9.81, physicsClientId=self._physics_client)
        p.setTimeStep(self.sim_dt, physicsClientId=self._physics_client)

        if self.render_mode == "human":
            p.setRealTimeSimulation(0, physicsClientId=self._physics_client)
            p.resetDebugVisualizerCamera(
                cameraDistance=CAM_DIST_DEFAULT,
                cameraYaw=CAM_YAW_DEFAULT,
                cameraPitch=CAM_PITCH_DEFAULT,
                cameraTargetPosition=CAM_TARGET,
                physicsClientId=self._physics_client)
            for f in [p.COV_ENABLE_RGB_BUFFER_PREVIEW,
                      p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                      p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW]:
                p.configureDebugVisualizer(f, 0,
                                           physicsClientId=self._physics_client)

            self._slider_dist = p.addUserDebugParameter(
                "Cam Distance", 1.0, 8.0, CAM_DIST_DEFAULT,
                physicsClientId=self._physics_client)
            self._slider_yaw = p.addUserDebugParameter(
                "Cam Yaw", -180.0, 180.0, CAM_YAW_DEFAULT,
                physicsClientId=self._physics_client)
            self._slider_pitch = p.addUserDebugParameter(
                "Cam Pitch", -89.0, 0.0, CAM_PITCH_DEFAULT,
                physicsClientId=self._physics_client)

    def _build_scene(self):
        p.loadURDF("plane.urdf", physicsClientId=self._physics_client)
        self.table = Table(self._physics_client,
                           offset_x=TABLE_OFFSET_X, offset_y=0.0)
        self.robot = Robot(urdf_path=self.urdf_path,
                           physics_client=self._physics_client,
                           home_pose=HOME_POSE, base_pos=ROBOT_BASE_POS)
        self._scene_ready = True

    def _disconnect(self):
        if self._physics_client is not None:
            try:
                p.disconnect(physicsClientId=self._physics_client)
            except Exception:
                pass
            self._physics_client = None
            self._scene_ready    = False
            self.robot = self.table = self.ball = None
            self._slider_dist = self._slider_yaw = self._slider_pitch = None

    def _update_camera(self):
        if self.render_mode != "human" or self._slider_dist is None:
            return
        try:
            dist  = p.readUserDebugParameter(self._slider_dist,
                                              physicsClientId=self._physics_client)
            yaw   = p.readUserDebugParameter(self._slider_yaw,
                                              physicsClientId=self._physics_client)
            pitch = p.readUserDebugParameter(self._slider_pitch,
                                              physicsClientId=self._physics_client)
            p.resetDebugVisualizerCamera(
                cameraDistance=dist, cameraYaw=yaw, cameraPitch=pitch,
                cameraTargetPosition=CAM_TARGET,
                physicsClientId=self._physics_client)
        except Exception:
            pass

    # ══════════════════════════════════════════════════════════
    # Swing IKs
    # ══════════════════════════════════════════════════════════

    def _compute_swing_iks(self, hit_point, ball_vel):
        speed = np.linalg.norm(ball_vel)
        approach_dir = (ball_vel / speed if speed > 0.1
                        else np.array([-1., 0., 0.]))

        pre_pos = hit_point + approach_dir * APPROACH_OFFSET
        pre_pos[2] = np.clip(pre_pos[2], TABLE_TOP_Z + 0.1, 1.6)

        fol_pos = hit_point - approach_dir * FOLLOW_THROUGH
        fol_pos[2] = np.clip(fol_pos[2], TABLE_TOP_Z + 0.1, 1.6)

        ik_pre = self.robot.compute_ik(pre_pos)
        ik_hit = self.robot.compute_ik(hit_point)
        ik_fol = self.robot.compute_ik(fol_pos)

        self._pre_swing_ik = ik_pre if ik_pre is not None else HOME_POSE.copy()
        self._hit_point_ik = ik_hit if ik_hit is not None else HOME_POSE.copy()
        self._follow_ik    = ik_fol if ik_fol is not None else HOME_POSE.copy()

    def _get_current_ik_target(self):
        if self._time_to_hit > SWING_TIME:
            return self._pre_swing_ik
        else:
            t = np.clip(1.0 - self._time_to_hit / SWING_TIME, 0.0, 1.0)
            return (self._hit_point_ik * (1 - t) + self._follow_ik * t
                    ).astype(np.float32)

    # ══════════════════════════════════════════════════════════
    # Debug visuals
    # ══════════════════════════════════════════════════════════

    def _draw_tcp_to_hit(self, tcp_pos):
        if self.render_mode != "human":
            return
        p.addUserDebugLine(
            tcp_pos.tolist(), self._hit_point.tolist(),
            lineColorRGB=[0., 1., 1.], lineWidth=1.5,
            lifeTime=self.control_dt * 4,
            physicsClientId=self._physics_client)

    def _draw_hud(self):
        if self.render_mode != "human":
            return
        mode_label = {
            "full":          f"FULL  α={self.curriculum_alpha:.2f}",
            "no_curriculum": "NO-CURRICULUM (α=0 fixed)",
            "no_ik":         "NO-IK (Pure SAC)",
            "no_residual":   "NO-RESIDUAL (Pure IK)",
        }[self.ablation_mode]
        swing = ("PRE-SWING" if self._time_to_hit > SWING_TIME
                 else "SWINGING!")
        p.addUserDebugText(
            f"[{mode_label}]  {swing}",
            [-0.5, 0., 1.8], textColorRGB=[1., 1., 0.], textSize=1.0,
            lifeTime=self.control_dt * 6,
            physicsClientId=self._physics_client)

    # ══════════════════════════════════════════════════════════
    # Gymnasium API
    # ══════════════════════════════════════════════════════════

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._connect()
        if not self._scene_ready:
            self._build_scene()

        if self.render_mode == "human":
            p.removeAllUserDebugItems(physicsClientId=self._physics_client)
            self._slider_dist = p.addUserDebugParameter(
                "Cam Distance", 1.0, 8.0, CAM_DIST_DEFAULT,
                physicsClientId=self._physics_client)
            self._slider_yaw = p.addUserDebugParameter(
                "Cam Yaw", -180.0, 180.0, CAM_YAW_DEFAULT,
                physicsClientId=self._physics_client)
            self._slider_pitch = p.addUserDebugParameter(
                "Cam Pitch", -89.0, 0.0, CAM_PITCH_DEFAULT,
                physicsClientId=self._physics_client)

        self.robot.reset()

        if self.ball is not None:
            try:
                p.removeBody(self.ball.body_id,
                             physicsClientId=self._physics_client)
            except Exception:
                pass

        ball_pos0, ball_vel0 = self._sample_ball_launch()
        self._ball_init_pos  = ball_pos0.copy()
        self._ball_init_vel  = ball_vel0.copy()
        self.ball = Ball(physics_client=self._physics_client,
                         init_pos=ball_pos0, init_vel=ball_vel0)

        traj_fine = BallTrajectory(dt=0.01, bounce=True)
        traj_pos_f, traj_vel_f, traj_t_f = traj_fine.predict(
            ball_pos0, ball_vel0, t_max=3.0)

        ws  = WorkspaceChecker(self.robot)
        sel = HitPointSelector(
            trajectory_pos=traj_pos_f, trajectory_vel=traj_vel_f,
            trajectory_t=traj_t_f, workspace_checker=ws,
            robot=self.robot, current_joint_pos=HOME_POSE,
            net_x=TABLE_NET_X)

        result    = sel.select()
        hit_found = result is not None

        if hit_found:
            self._hit_point   = np.array(result["position"], dtype=np.float32)
            self._time_to_hit = float(result["time"])
            hit_vel           = np.array(result["velocity"], dtype=np.float32)
        else:
            # FIX v2: PyBullet IK không hoàn toàn deterministic giữa các lần
            # gọi — verify TRỰC TIẾP bằng compute_ik(hit_point) giống chính
            # xác cách _compute_swing_iks() sẽ gọi, KHÔNG dùng candidate
            # riêng rồi tin tưởng kết quả cũ.
            fallback_candidates = [
                np.array([0.45, 0.0, 0.55], dtype=np.float32),
                np.array([0.40, 0.0, 0.60], dtype=np.float32),
                np.array([0.50, 0.0, 0.50], dtype=np.float32),
                np.array([0.55, 0.0, 0.55], dtype=np.float32),
                np.array([0.35, 0.0, 0.65], dtype=np.float32),
                np.array([0.45, 0.1, 0.55], dtype=np.float32),
                np.array([0.45, -0.1, 0.55], dtype=np.float32),
            ]
            hit_vel = ball_vel0.copy()
            speed_fb = np.linalg.norm(hit_vel)
            approach_dir_fb = (hit_vel / speed_fb if speed_fb > 0.1
                               else np.array([-1., 0., 0.], dtype=np.float32))

            found_valid_fallback = False
            for candidate in fallback_candidates:
                # verify NGAY bằng đúng 3 lệnh compute_ik sẽ dùng sau đó
                test_pre = candidate + approach_dir_fb * APPROACH_OFFSET
                test_fol = candidate - approach_dir_fb * FOLLOW_THROUGH
                ik_pre_test = self.robot.compute_ik(test_pre)
                ik_hit_test = self.robot.compute_ik(candidate)
                ik_fol_test = self.robot.compute_ik(test_fol)

                if (ik_pre_test is not None and
                    ik_hit_test is not None and
                    ik_fol_test is not None):
                    self._hit_point = candidate
                    found_valid_fallback = True
                    break

            if not found_valid_fallback:
                # Tất cả candidates đều fail — dùng HOME_POSE cartesian
                # (robot đã ở đó, chắc chắn không lỗi, nhưng episode này
                #  sẽ có chất lượng thấp — chấp nhận được vì hiếm xảy ra)
                self._hit_point = self.robot.get_tcp_position()

            self._time_to_hit = 1.0

        # no_residual / no_ik vẫn cần hit_point cho observation + reward,
        # nhưng chỉ "full"/"no_curriculum" thực sự dùng 3 swing IK để điều khiển
        self._compute_swing_iks(self._hit_point, hit_vel)

        self._step_count    = 0
        self._hit_attempted = False
        self._tcp_pos_prev  = self.robot.get_tcp_position()

        self.reward_fn = RewardFunction(
            hit_point=self._hit_point,
            net_x=TABLE_NET_X,
            swing_time=SWING_TIME)

        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray):
        assert self._physics_client is not None
        self._update_camera()

        # ── Tính q_target theo ablation_mode ──────────────────
        if self.ablation_mode == "no_ik":
            # Pure SAC: action map trực tiếp ra full joint range
            q_low  = JOINT_POS_LIMITS[:, 0]
            q_high = JOINT_POS_LIMITS[:, 1]
            q_target = q_low + (action + 1.0) / 2.0 * (q_high - q_low)
            q_target = q_target.astype(np.float32)

        elif self.ablation_mode == "no_residual":
            # Pure IK: bỏ qua action hoàn toàn
            ik_target = self._get_current_ik_target()
            q_target  = ik_target.astype(np.float32)

        else:
            # "full" hoặc "no_curriculum": công thức residual chuẩn
            # (no_curriculum: curriculum_alpha được set=0 cố định từ ngoài)
            ik_target = self._get_current_ik_target()
            residual  = (1.0 - self.curriculum_alpha) * action * MAX_RESIDUAL
            q_target  = np.clip(
                ik_target + residual,
                JOINT_POS_LIMITS[:, 0],
                JOINT_POS_LIMITS[:, 1],
            ).astype(np.float32)

        self.robot.set_joint_positions(q_target)

        for _ in range(self.sim_steps_per_ctrl):
            self.ball.apply_aerodynamics()
            p.stepSimulation(physicsClientId=self._physics_client)

        if self.render_mode == "human":
            time.sleep(self.control_dt / self.render_speed)

        self._step_count  += 1
        self._time_to_hit  = max(0.0, self._time_to_hit - self.control_dt)

        joint_pos, joint_vel = self.robot.get_joint_states()
        ball_pos,  ball_vel  = self.ball.get_state()
        tcp_pos              = self.robot.get_tcp_position()

        tcp_vel = (tcp_pos - self._tcp_pos_prev) / self.control_dt
        self._tcp_pos_prev = tcp_pos.copy()

        self._draw_tcp_to_hit(tcp_pos)
        self._draw_hud()

        hit_occurred = self._check_hit(tcp_pos, ball_pos)
        if hit_occurred and not self._hit_attempted:
            self._hit_attempted = True
            if self.render_mode == "human":
                p.addUserDebugText("HIT!", tcp_pos.tolist(),
                                   textColorRGB=[1., 1., 1.], textSize=2.5,
                                   lifeTime=1.0,
                                   physicsClientId=self._physics_client)

        reward = self.reward_fn.compute(
            joint_pos=joint_pos, joint_vel=joint_vel,
            tcp_pos=tcp_pos, tcp_vel=tcp_vel,
            ball_pos=ball_pos, ball_vel=ball_vel,
            hit_occurred=hit_occurred, time_to_hit=self._time_to_hit,
            action=action)

        terminated = self._is_terminated(ball_pos)
        truncated  = self._step_count >= self.max_episode_steps

        return (self._get_obs(), reward, terminated, truncated,
                self._get_info(hit_occurred=hit_occurred,
                               tcp_pos=tcp_pos, ball_pos=ball_pos))

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_rgb()

    def close(self):
        self._disconnect()

    # ══════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════

    def _get_obs(self):
        jp, jv = self.robot.get_joint_states()
        bp, bv = self.ball.get_state()
        return np.concatenate([
            jp.astype(np.float32), jv.astype(np.float32),
            bp.astype(np.float32), bv.astype(np.float32),
            self._hit_point,
            np.array([self._time_to_hit], dtype=np.float32),
        ])

    def _get_info(self, **kwargs):
        info = {"step": self._step_count,
                "hit_point": self._hit_point.copy(),
                "time_to_hit": self._time_to_hit,
                "hit_attempted": self._hit_attempted,
                "curriculum_alpha": self.curriculum_alpha,
                "ablation_mode": self.ablation_mode}
        info.update(kwargs)
        return info

    def _is_terminated(self, ball_pos):
        if ball_pos[2] < BALL_Z_DEAD:      return True
        if ball_pos[0] < BALL_X_BEHIND:    return True
        if ball_pos[0] > BALL_X_FAR:       return True
        if abs(ball_pos[1]) > BALL_Y_SIDE: return True
        if self._hit_attempted and ball_pos[0] < ROBOT_BASE_POS[0] - 0.3:
            return True
        return False

    def _check_hit(self, tcp_pos, ball_pos):
        return float(np.linalg.norm(tcp_pos - ball_pos)) < HIT_RADIUS

    def _sample_ball_launch(self):
        rng = self.np_random
        pos = np.array([rng.uniform(2.0, 2.8),
                         rng.uniform(-0.4, 0.4),
                         rng.uniform(1.0, 1.5)], dtype=np.float32)
        vel = np.array([rng.uniform(-3.0, -2.0),
                         rng.uniform(-0.3,  0.3),
                         rng.uniform(-1.0,  0.0)], dtype=np.float32)
        return pos, vel

    def _render_rgb(self):
        w, h = 640, 480
        vm = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=CAM_TARGET,
            distance=CAM_DIST_DEFAULT, yaw=CAM_YAW_DEFAULT,
            pitch=CAM_PITCH_DEFAULT, roll=0, upAxisIndex=2,
            physicsClientId=self._physics_client)
        pm = p.computeProjectionMatrixFOV(fov=60, aspect=w/h,
                                           nearVal=0.1, farVal=10.0,
                                           physicsClientId=self._physics_client)
        _, _, rgb, _, _ = p.getCameraImage(w, h, vm, pm,
                                            physicsClientId=self._physics_client)
        return np.array(rgb, dtype=np.uint8)[:, :, :3]