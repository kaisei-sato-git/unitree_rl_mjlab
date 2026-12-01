"""Headless landing evaluation (Unitree-GO2-Biped-Landing).

Usage: python scripts/eval_landing.py <ckpt.pt> [...]
256 robots start tipping from the hind-leg stance holding the cushion; the
policy runs for 6 s. Reports:
  stand    % standing on four legs at the end (tilt < 20 deg, base > 0.25 m)
  body_hit % that hit the ground with anything but the feet (> 10 N)
  F_front  peak front-foot ground force [N]: mean / 95th percentile
  qd_max   peak joint speed [rad/s]: mean over robots
  t_land   mean time until both front feet first touch the ground [s]
  pitch0   mean start pitch (90 = base vertical)
  t_stand  mean time until first standing on four legs [s]
  qd_mean  mean joint speed over the episode [rad/s] (thrashing)
  arate    mean |action change| per step (thrashing)
Env TASK (default Unitree-GO2-Biped-Landing), FALLEN=<0..1> overrides the
fraction of already-fallen starts, SECONDS (default 6).
Env CHECK=1 prints the robot geom names and the start state, then exits.
"""
import math, os, sys
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import mjlab, mjlab.tasks  # noqa
import src.tasks  # noqa
from tensordict import TensorDict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from play_switch import load_actor
torch.set_num_threads(1)
dev = "cuda:0"
TASK = os.environ.get("TASK", "Unitree-GO2-Biped-Landing")
SECONDS = float(os.environ.get("SECONDS", "6"))
N, STEPS = 256, int(SECONDS * 50)
cfg = load_env_cfg(TASK, play=True)
if "FALLEN" in os.environ:
  cfg.events["reset_base"].params["fallen_prob"] = float(os.environ["FALLEN"])
cfg.seed = 0
cfg.scene.num_envs = N
cfg.episode_length_s = SECONDS + 1.0
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
u = env.unwrapped
robot, box = u.scene["robot"], u.scene["box"]
front, body = u.scene["front_feet_touch"], u.scene["body_touch"]


def pitch_deg():  # angle of base x above the horizontal (90 = vertical)
  return torch.rad2deg(torch.asin(torch.clamp(-robot.data.projected_gravity_b[:, 0], -1, 1)))


if os.environ.get("CHECK"):
  print("geoms:", robot.geom_names)
  obs, _ = env.reset()
  p = pitch_deg()
  gids, _ = robot.find_geoms(("RL_foot_collision", "RR_foot_collision"))
  fz = robot.data.geom_pos_w[:, gids, 2].min(1).values
  rel = box.data.root_link_pos_w - robot.data.root_link_pos_w
  print(f"pitch {p.min():.0f}..{p.max():.0f}  base z {robot.data.root_link_pos_w[:,2].min():.2f}..{robot.data.root_link_pos_w[:,2].max():.2f}"
        f"  hind foot z {fz.min():.3f}..{fz.max():.3f}  cushion dist {rel.norm(dim=1).mean():.2f} m  obs {obs['actor'].shape}")
  zero = torch.zeros(N, u.action_manager.total_action_dim, device=dev)
  p0 = pitch_deg()
  w_b = robot.data.root_link_ang_vel_b[:, 1]
  for _ in range(5):
    env.step(zero)
  dp = pitch_deg() - p0
  print(f"after 0.1 s: pitch change vs base-y rate: corr {torch.corrcoef(torch.stack([dp, w_b]))[0,1]:.2f} (negative = y>0 tips forward)")
  sys.exit(0)

for ck in sys.argv[1:]:
  actor, _ = load_actor(str(REPO / ck), dev)
  obs, _ = env.reset()
  p0 = pitch_deg().clone()
  hit = torch.zeros(N, dtype=torch.bool, device=dev)
  fmax = torch.zeros(N, device=dev)
  qdmax = torch.zeros(N, device=dev)
  t_land = torch.full((N,), float("nan"), device=dev)
  t_stand = torch.full((N,), float("nan"), device=dev)
  qd_sum = torch.zeros(N, device=dev)
  ar_sum = torch.zeros(N, device=dev)
  prev = None
  with torch.no_grad():
    for t in range(STEPS):
      act = actor(TensorDict({"policy": obs["actor"]}, batch_size=[N]))
      if prev is not None:
        ar_sum += torch.linalg.norm(act - prev, dim=1)
      prev = act
      obs, *_ = env.step(act)
      qd_sum += robot.data.joint_vel.abs().mean(1)
      gg = robot.data.projected_gravity_b
      st = (gg[:, 2] < -math.cos(math.radians(20))) & (robot.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2] > 0.25)
      first = st & torch.isnan(t_stand)
      t_stand[first] = (t + 1) * u.step_dt
      ff = torch.linalg.norm(front.data.force_history, dim=-1).amax(dim=2)  # [N, 2]
      fmax = torch.maximum(fmax, ff.max(1).values)
      both = (ff > 1.0).all(1) & torch.isnan(t_land)
      t_land[both] = (t + 1) * u.step_dt
      bf = torch.linalg.norm(body.data.force_history, dim=-1)
      hit |= (bf > 10.0).flatten(1).any(1)
      qdmax = torch.maximum(qdmax, robot.data.joint_vel.abs().max(1).values)
  g = robot.data.projected_gravity_b
  stand = (g[:, 2] < -math.cos(math.radians(20))) & (robot.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2] > 0.25)
  name = f"{ck.split('/')[-2][:26]}/{ck.split('/')[-1]}"
  print(f"{name:42s} stand={stand.float().mean()*100:5.1f}% body_hit={hit.float().mean()*100:5.1f}% "
        f"F_front={fmax.mean():4.0f}/{fmax.quantile(0.95):4.0f}N qd_max={qdmax.mean():4.1f} "
        f"t_land={torch.nanmean(t_land):.2f}s t_stand={torch.nanmean(t_stand):.2f}s qd_mean={qd_sum.mean()/STEPS:.2f} "
        f"arate={ar_sum.mean()/(STEPS-1):.3f} pitch0={p0.mean():.0f}", flush=True)
env.close()
