"""Headless evaluation of Unitree-GO2-Wipe-Stand checkpoints.

N robots, 10 s, full force range (play config: no force curriculum, no obs
noise). Every checkpoint gets the same commands (same seed before reset).
Prints: % fallen (non-foot geom on the ground or tilt > 50 deg), FL foot error
[cm] averaged over t = 2-10 s (robots that did not fall), % of time within 5 cm,
the error by commanded force |F| (0 / <15 / 15-30 / >30 N) and by target height,
max |torque| of the FL joints and mean |torque| of the rear thighs (% of limit),
and base drift [cm].
Usage: python scripts/eval_wipe.py <ckpt.pt> [...]
"""
import math, os, sys
from pathlib import Path
import torch
from tensordict import TensorDict
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import mjlab.tasks  # noqa
import src.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from play_switch import load_actor
torch.set_num_threads(1)
dev = "cuda:0"
N = int(os.environ.get("N", "1024"))
STEPS, T0 = 500, 100  # 10 s; statistics from 2 s (after the 1 s force fade-in)
TASK = os.environ.get("TASK", "Unitree-GO2-Wipe-Stand")
cfg = load_env_cfg(TASK, play=True)
cfg.seed = 0
cfg.scene.num_envs = N
cfg.episode_length_s = 1e6
cfg.terminations = {}  # measure falls ourselves, never reset
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
u = env.unwrapped
robot = u.scene["robot"]
cmd = u.command_manager.get_term("foot")
names = robot.joint_names
limit = torch.tensor([45.0 if "calf" in n else 23.5 for n in names], device=dev)
fl = [i for i, n in enumerate(names) if n.startswith("FL")]
rthigh = [i for i, n in enumerate(names) if n.startswith("R") and "thigh" in n]
print("ckpt            fall%  err_cm  in5cm%  | err by |F|: 0 / <15 / 15-30 / >30 N | by z: <0.15 / 0.15-0.3 / >0.3 m"
      " | FL max tq% (hip,thigh,calf) | rear thigh mean% | drift_cm")
for ck in sys.argv[1:]:
  actor, _ = load_actor(str(REPO / ck) if not ck.startswith("/") else ck, dev)
  torch.manual_seed(0)
  obs, _ = env.reset()
  p0 = robot.data.root_link_pos_w[:, :2].clone()
  fell = torch.zeros(N, dtype=torch.bool, device=dev)
  err_sum = torch.zeros(N, device=dev); in5 = torch.zeros(N, device=dev)
  tq_max = torch.zeros(len(names), device=dev); rt_sum = 0.0
  with torch.no_grad():
    for t in range(STEPS):
      a = actor(TensorDict({"policy": obs["actor"]}, batch_size=[N]))
      obs, *_ = env.step(a)
      touch = u.scene["nonfoot_ground_touch"].data.found.reshape(N, -1).sum(-1) > 0
      tilt = robot.data.projected_gravity_b[:, 2] > -math.cos(math.radians(50))
      fell |= touch | tilt
      if t >= T0:
        e = cmd.foot_pos_error()
        err_sum += e; in5 += (e < 0.05).float()
        tq = robot.data.actuator_force.abs() if hasattr(robot.data, "actuator_force") else robot.data.applied_torque.abs()
        tq_max = torch.maximum(tq_max, (tq * (~fell).float().unsqueeze(1)).amax(0))
        rt_sum += float((tq[~fell][:, rthigh] / 23.5).mean()) if (~fell).any() else 0.0
  n = STEPS - T0
  ok = ~fell
  err = err_sum / n
  F = cmd.force_cmd.norm(dim=1)
  z = cmd.pos_cmd[:, 2]
  def m(mask):
    mask = mask & ok
    return f"{err[mask].mean()*100:5.1f}" if mask.any() else "  -  "
  fb = " / ".join(m(x) for x in (F == 0, (F > 0) & (F < 15), (F >= 15) & (F < 30), F >= 30))
  zb = " / ".join(m(x) for x in (z < 0.15, (z >= 0.15) & (z < 0.3), z >= 0.3))
  tqp = (tq_max / limit * 100)[fl].tolist()
  drift = (robot.data.root_link_pos_w[:, :2] - p0).norm(dim=1)[ok].mean() * 100
  name = Path(ck).name
  print(f"{name:14s} {fell.float().mean()*100:6.1f} {err[ok].mean()*100:7.2f} {in5[ok].mean()/n*100:7.1f}  | {fb} | {zb} |"
        f" {tqp[0]:4.0f} {tqp[1]:4.0f} {tqp[2]:4.0f} | {rt_sum/n*100:5.1f} | {drift:5.1f}", flush=True)
env.close()
