"""Switching test: biped cushion-hold policy -> landing policy when tipping.

Usage: python scripts/eval_switch.py <biped_ckpt.pt> <landing_ckpt.pt>
Env: PUSHES="0,0.8,1.0,1.2" (m/s, horizontal, random direction, at 3 s),
     TRIGGERS="none,70,60,50" (forward trigger angle [deg]; none = never switch).

Each robot stands on its hind legs holding the cushion (Unitree-GO2-Biped-Cushion,
no terminations), is pushed once at 3 s and runs for 12 s in total. It
switches to the landing policy (for good) when
  angle < trigger   (tipping forward; angle = base x above the horizontal, 90 = vertical,
                     > 90 = leaning back, computed with atan2 so it goes past 90)
  or angle > BACK (default 105, leaning back) or |roll| > ROLL (default 30 deg).
The landing policy has its own observations (42: ang vel, gravity, joint pos
relative to the quadruped default, joint vel, its last action) and actions
(quadruped default + 0.5 a); they are converted to the biped env's action
(biped default + 0.25 a, actuator order).

Reports per (push, trigger):
  switched  % robots that switched (with push 0 these are false alarms)
  t_sw      mean switch time after the push [s]
  angle_sw  mean angle at the switch
  4legs     % standing on four legs at the end (tilt < 20 deg, base > 0.25 m)
  biped     % still standing on the hind legs at the end
  hit       % whose base/head/front legs (not feet)/hips touched the ground
  shin      % whose hind thigh/shin touched the ground
  F_front   mean peak front-foot force [N] (switched robots)
"""
import math, os, re, sys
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
from src.assets.robots.unitree_go2.go2_constants import INIT_STATE as GO2_QUAD_INIT
torch.set_num_threads(1)
dev = "cuda:0"
N = 256
PUSH_T, STEPS = 150, 600  # push at 3 s, 12 s total (50 Hz)
PUSHES = [float(x) for x in os.environ.get("PUSHES", "0,0.8,1.0,1.2").split(",")]
TRIGGERS = os.environ.get("TRIGGERS", "none,70,60,50").split(",")
BACK = float(os.environ.get("BACK", "105"))
ROLL = float(os.environ.get("ROLL", "30"))
LAND_SCALE, BIPED_SCALE = 0.5, 0.25

cfg = load_env_cfg("Unitree-GO2-Biped-Cushion", play=True)
cfg.seed = 0
cfg.scene.num_envs = N
cfg.episode_length_s = 13.0
cfg.terminations = {}
cfg.observations["actor"].enable_corruption = False
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
u = env.unwrapped
robot = u.scene["robot"]
fall, leg = u.scene["fall_ground_touch"], u.scene["leg_ground_touch"]
term = u.action_manager.get_term("joint_pos")
off_biped = term._offset[0].clone()  # actuator order
act_names = term._target_names if hasattr(term, "_target_names") else robot.actuator_names
off_quad = torch.zeros_like(off_biped)
for i, name in enumerate(act_names):
  for pat, val in GO2_QUAD_INIT.joint_pos.items():
    if re.fullmatch(pat, name):
      off_quad[i] = val
quad_joint = torch.zeros(len(robot.joint_names), device=dev)  # joint order (obs)
for i, name in enumerate(robot.joint_names):
  for pat, val in GO2_QUAD_INIT.joint_pos.items():
    if re.fullmatch(pat, name):
      quad_joint[i] = val
foot_mask = torch.tensor([bool(re.search(r"F[LR]_foot", n)) for n in fall.primary_names], device=dev)

biped_actor, _ = load_actor(str(REPO / sys.argv[1]), dev)
land_actor, _ = load_actor(str(REPO / sys.argv[2]), dev)


def angle_deg():
  g = robot.data.projected_gravity_b
  return torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2]))


def roll_deg():
  g = robot.data.projected_gravity_b
  return torch.rad2deg(torch.asin(torch.clamp(g[:, 1], -1, 1))).abs()


def land_obs(last):
  d = robot.data
  return torch.cat([d.root_link_ang_vel_b, d.projected_gravity_b, d.joint_pos - quad_joint, d.joint_vel, last], 1)


print(f"N={N} push at 3 s, 12 s total, BACK={BACK} ROLL={ROLL}  biped={sys.argv[1].split('/')[-1]} landing={sys.argv[2].split('/')[-1]}")
for P in PUSHES:
  for trig in TRIGGERS:
    obs, _ = env.reset()
    sw = torch.zeros(N, dtype=torch.bool, device=dev)
    why = torch.zeros(N, 3, dtype=torch.bool, device=dev)  # fwd, back, roll
    t_sw = torch.full((N,), float("nan"), device=dev)
    a_sw = torch.full((N,), float("nan"), device=dev)
    last = torch.zeros(N, off_biped.numel(), device=dev)
    hit = torch.zeros(N, dtype=torch.bool, device=dev)
    shin = torch.zeros(N, dtype=torch.bool, device=dev)
    fmax = torch.zeros(N, device=dev)
    with torch.no_grad():
      for t in range(STEPS):
        if t == PUSH_T and P > 0:
          ang = torch.rand(N, device=dev) * 2 * math.pi
          v = robot.data.root_link_vel_w.clone()
          v[:, 0] += P * torch.cos(ang); v[:, 1] += P * torch.sin(ang)
          robot.write_root_link_velocity_to_sim(v)
        if trig != "none":
          a = angle_deg()
          if trig == "now":  # switch everyone at t=0 (checks the action conversion)
            c = torch.stack([torch.ones_like(sw), torch.zeros_like(sw), torch.zeros_like(sw)], 1)
          else:
            c = torch.stack([a < float(trig), a > BACK, roll_deg() > ROLL], 1)
          new = ~sw & c.any(1)
          why[new] = c[new]
          t_sw[new] = (t - PUSH_T) * u.step_dt
          a_sw[new] = a[new]
          sw |= new
        act = biped_actor(TensorDict({"policy": obs["actor"]}, batch_size=[N]))
        if sw.any():
          la = land_actor(TensorDict({"policy": land_obs(last)}, batch_size=[N]))
          last = torch.where(sw[:, None], la, torch.zeros_like(la))
          conv = (off_quad + LAND_SCALE * la - off_biped) / BIPED_SCALE
          act = torch.where(sw[:, None], conv, act)
        obs, *_ = env.step(act)
        ff = torch.linalg.norm(fall.data.force_history, dim=-1).amax(2)  # [N, G]
        hit |= (ff[:, ~foot_mask] > 10).any(1)
        fmax = torch.maximum(fmax, ff[:, foot_mask].max(1).values)
        lf = torch.linalg.norm(leg.data.force_history, dim=-1).amax(2)
        shin |= (lf > 10).any(1)
    g = robot.data.projected_gravity_b
    h = robot.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2]
    four = (g[:, 2] < -math.cos(math.radians(20))) & (h > 0.25)
    biped = (angle_deg() > 70) & (angle_deg() < 100) & (h > 0.40)
    fs = fmax[sw].mean() if sw.any() else torch.tensor(float("nan"))
    print(f"push={P:.1f} trig={trig:>4s} switched={sw.float().mean()*100:5.1f}% t_sw={torch.nanmean(t_sw):+.2f}s "
          f"angle_sw={torch.nanmean(a_sw):5.1f} 4legs={four.float().mean()*100:5.1f}% biped={biped.float().mean()*100:5.1f}% "
          f"hit={hit.float().mean()*100:5.1f}% shin={shin.float().mean()*100:5.1f}% F_front={fs:4.0f}N "
          f"why(fwd/back/roll)={'/'.join(str(int(x)) for x in why.sum(0).tolist())} "
          f"4legs|sw={four[sw].float().mean()*100 if sw.any() else float('nan'):5.1f}% hit|sw={hit[sw].float().mean()*100 if sw.any() else float('nan'):5.1f}% hit|~sw={hit[~sw].float().mean()*100 if (~sw).any() else float('nan'):5.1f}%", flush=True)
env.close()
