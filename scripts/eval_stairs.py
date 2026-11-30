"""Headless stairs evaluation: fixed forward command (env SPEED, default 0.8 m/s, 8 s), one step height.

Usage: python scripts/eval_stairs.py <difficulty 0.25=5cm .. 1.0=20cm> <up|down> <ckpt.pt> [...]
Prints mean forward distance, % of robots that went > 4 m, % that ever tilted > 70 deg.
"""
import math, sys
from pathlib import Path
from dataclasses import replace
import torch
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import mjlab, mjlab.tasks  # noqa
import src.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from play_switch import load_actor
torch.set_num_threads(1)
dev = "cuda:0"
diff = float(sys.argv[1])  # 0.25 -> 5 cm, 1.0 -> 20 cm
kind = sys.argv[2]  # up | down
ckpts = sys.argv[3:]
N, STEPS = 400, 400  # 8 s at 50 Hz
import os
SPEED = float(os.environ.get("SPEED", "0.8"))  # forward command [m/s]
cfg = load_env_cfg("Unitree-GO2-Rough-Blind-Stairs20", play=True)
cfg.seed = 0
cfg.scene.num_envs = N
gen = cfg.scene.terrain.terrain_generator
gen.seed = 0; gen.difficulty_range = (diff, diff)
key = "pyramid_stairs_inv" if kind == "up" else "pyramid_stairs"
gen.sub_terrains = {key: replace(gen.sub_terrains[key], proportion=1.0)}
cfg.terminations = {}
c = cfg.commands["twist"]
c.ranges = replace(c.ranges, lin_vel_x=(SPEED, SPEED), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=None)
c.heading_command = False; c.rel_standing_envs = 0.0; c.resampling_time_range = (1e6, 1e6)
if hasattr(c, "init_velocity_prob"): c.init_velocity_prob = 0.0
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
robot = env.unwrapped.scene["robot"]
for ck in ckpts:
  actor, _ = load_actor(str(REPO / ck), dev)
  obs, _ = env.reset()
  p0 = robot.data.root_link_pos_w.clone(); fell = torch.zeros(N, dtype=torch.bool, device=dev)
  q0 = robot.data.root_link_quat_w.clone()
  with torch.no_grad():
    for _ in range(STEPS):
      obs, *_ = env.step(actor(__import__("tensordict").TensorDict({"policy": obs["actor"]}, batch_size=[N])))
      g = robot.data.projected_gravity_b[:, 2]
      fell |= g > -math.cos(math.radians(70))
  d = robot.data.root_link_pos_w - p0
  # forward = initial heading direction
  w, x, y, z = q0.unbind(-1); yaw = torch.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
  fwd = d[:, 0]*torch.cos(yaw) + d[:, 1]*torch.sin(yaw)
  print(f"v={SPEED} {kind:4s} step={diff*20:4.1f}cm {ck.split('/')[-2][:22]}/{ck.split('/')[-1]:14s} fwd={fwd.mean():5.2f}m reach4m={(fwd>4).float().mean()*100:5.1f}% fell={fell.float().mean()*100:5.1f}% dz={d[:,2].mean():+.2f}", flush=True)
env.close()
