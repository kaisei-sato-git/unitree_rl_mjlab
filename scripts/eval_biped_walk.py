"""Headless evaluation of Unitree-GO2-Biped-Cushion-Walk checkpoints.

N robots, 20 s each: the cushion is dropped at reset, the command is zero for
the first 2 s (catch), then fixed at (VX m/s forward = belly direction, WZ
rad/s yaw) for the rest of the episode. No terminations (counted here).
Prints: % that dropped the cushion, % fallen, mean forward speed and yaw rate
achieved during 6-20 s (alive robots only), fraction of that time with exactly
one hind foot in the air, and mean hind thigh/calf torque (% of the limit).
Usage: VX=0.2 WZ=0.0 python scripts/eval_biped_walk.py <ckpt.pt> [...]
"""
import math, os, sys
from dataclasses import replace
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
from src.tasks.biped.config.go2.env_cfgs import GO2_CUSHION_MAX_ERROR, GO2_CUSHION_MIN_BASE_X
from src.tasks.biped.mdp import biped_velocity, load_dropped
torch.set_num_threads(1)
dev = "cuda:0"
N, STEPS, T0 = 256, 1000, 300  # 20 s; measure from 6 s
VX, WZ = float(os.environ.get("VX", "0.2")), float(os.environ.get("WZ", "0.0"))
cfg = load_env_cfg("Unitree-GO2-Biped-Cushion-Walk", play=True)
cfg.seed = 0
cfg.scene.num_envs = N
cfg.episode_length_s = 1e6
cfg.terminations = {}
c = cfg.commands["twist"]
c.ranges = replace(c.ranges, lin_vel_x=(VX, VX), lin_vel_y=(0.0, 0.0), ang_vel_z=(WZ, WZ))
c.rel_standing_envs = 0.0
c.resampling_time_range = (1e6, 1e6)
c.hold_time_range = (2.0, 2.0)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
u = env.unwrapped
robot = u.scene["robot"]
names = robot.joint_names
limit = torch.tensor([45.0 if "calf" in n else 23.5 for n in names], device=dev)
hind = {k: [i for i, n in enumerate(names) if n.startswith("R") and k in n] for k in ("thigh", "calf")}
for ck in sys.argv[1:]:
  actor, _ = load_actor(str(REPO / ck) if not ck.startswith("/") else ck, dev)
  obs, _ = env.reset()
  fell = torch.zeros(N, dtype=torch.bool, device=dev); dropped = torch.zeros_like(fell)
  vsum = torch.zeros(N, 3, device=dev); single = torch.zeros(N, device=dev); tq = torch.zeros(len(names), device=dev); n = 0
  with torch.no_grad():
    for t in range(STEPS):
      obs, *_ = env.step(actor(TensorDict({"policy": obs["actor"]}, batch_size=[N])))
      touch = u.scene["fall_ground_touch"].data.found.sum(-1) > 0
      fell |= touch | (-robot.data.projected_gravity_b[:, 0] < math.sin(math.radians(45)))
      dropped |= load_dropped(u, GO2_CUSHION_MAX_ERROR, GO2_CUSHION_MIN_BASE_X)
      if t >= T0:
        vsum += biped_velocity(u)
        air = u.scene["hind_feet_contact"].data.current_air_time
        single += ((air > 0).sum(1) == 1).float()
        ok = ~fell
        if ok.any(): tq += (robot.data.qfrc_actuator[ok].abs() / limit).mean(0)
        n += 1
  ok = ~fell & ~dropped
  v = vsum[ok] / n if ok.any() else torch.full((1, 3), float("nan"), device=dev)
  print(f"VX={VX:+.2f} WZ={WZ:+.2f} {ck.split('/')[-2][:26]}/{ck.split('/')[-1]:14s} "
        f"dropped={dropped.float().mean()*100:5.1f}% fell={fell.float().mean()*100:5.1f}% "
        f"vx={v[:,0].mean():+.3f} (sd {v[:,0].std():.3f}) vy={v[:,1].mean():+.3f} wz={v[:,2].mean():+.3f} "
        f"single_stance={single[ok].mean()/n*100 if ok.any() else float('nan'):4.1f}% "
        f"torque(hind thigh/calf)={tq[hind['thigh']].mean()/n*100:3.0f}%/{tq[hind['calf']].mean()/n*100:3.0f}%", flush=True)
env.close()
