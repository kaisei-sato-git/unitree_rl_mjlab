"""Headless evaluation of Unitree-GO2-Biped checkpoints (stand in place).

For each checkpoint, N robots start on their hind legs and run for 20 s with a
zero command. At t = 5 s each robot gets a horizontal push (random direction,
speed PUSH m/s, env var, default 0.5; 0 disables).
Prints (quiet = 1-5 s before the push: mean |torque| and % of time above 90% of the limit): % fallen (base/front leg/hind hip touched the ground, or pitch < 45 deg),
mean horizontal drift from the start [m], mean |pitch - 90|, max |actuator
torque| per joint type as % of the limit (hip/thigh 23.5 Nm, calf 45 Nm),
and hind-foot contact switches per second (stepping rate).
With a box task (TASK=Unitree-GO2-Biped-Carry) also prints % that dropped the box
(> 0.15 m from the holding position;
for Unitree-GO2-Biped-CarryVar: load_dropped, also by shape box/cyl/sph) and the mean box offset error of the others.
Usage: [TASK=...] PUSH=0.5 python scripts/eval_biped.py <ckpt.pt> [...]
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
N, STEPS, PUSH_STEP = 256, 1000, 250  # 20 s at 50 Hz, push at 5 s
PUSH = float(os.environ.get("PUSH", "0.5"))
TASK = os.environ.get("TASK", "Unitree-GO2-Biped")
cfg = load_env_cfg(TASK, play=True)
cfg.seed = 0
cfg.scene.num_envs = N
cfg.episode_length_s = 1e6
fall_sensor = "fall_ground_touch"
cfg.terminations = {}  # measure falls ourselves, never reset
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
u = env.unwrapped
robot = u.scene["robot"]
names = robot.joint_names
limit = torch.tensor([45.0 if "calf" in n else 23.5 for n in names], device=dev)
kinds = {k: [i for i, n in enumerate(names) if k in n and n.startswith(side)]
         for k in ("hip", "thigh", "calf") for side in ("R",)}
front = [i for i, n in enumerate(names) if n.startswith("F")]
HAS_BOX = "box" in u.scene.entities
if HAS_BOX:
  from src.tasks.biped.config.go2.env_cfgs import GO2_BOX_MAX_ERROR, GO2_BOX_OFFSET
  from src.tasks.biped.mdp import box_offset_error, load_dropped, load_ref_error
  _reset = str(cfg.events["reset_base"].func)
  VAR = "reset_robot_and_load" in _reset or "reset_robot_and_cushion" in _reset
  if "reset_robot_and_cushion" in _reset:
    from src.tasks.biped.config.go2.env_cfgs import GO2_CUSHION_MAX_ERROR as GO2_LOAD_MAX_ERROR
    from src.tasks.biped.config.go2.env_cfgs import GO2_CUSHION_MIN_BASE_X as GO2_LOAD_MIN_BASE_X
  elif VAR:
    from src.tasks.biped.config.go2.env_cfgs import GO2_LOAD_MAX_ERROR, GO2_LOAD_MIN_BASE_X
for ck in sys.argv[1:]:
  actor, _ = load_actor(str(REPO / ck) if not ck.startswith("/") else ck, dev)
  obs, _ = env.reset()
  p0 = robot.data.root_link_pos_w[:, :2].clone()
  fell = torch.zeros(N, dtype=torch.bool, device=dev)
  tmax = torch.zeros(len(names), device=dev)
  tsum = torch.zeros(len(names), device=dev); tsat = torch.zeros(len(names), device=dev); nq = 0
  dev_pitch = torch.zeros(N, device=dev)
  foot_site = [robot.site_names.index(s) for s in ("RL", "RR")] if hasattr(robot, "site_names") else None
  prev_c = None; switches = torch.zeros(N, device=dev)
  dropped = torch.zeros(N, dtype=torch.bool, device=dev); box_err = torch.zeros(N, device=dev)
  with torch.no_grad():
    for t in range(STEPS):
      if t == PUSH_STEP and PUSH > 0:
        ang = torch.rand(N, device=dev) * 2 * math.pi
        v = robot.data.root_link_vel_w.clone()
        v[:, 0] += PUSH * torch.cos(ang); v[:, 1] += PUSH * torch.sin(ang)
        robot.write_root_link_velocity_to_sim(v)
      a = actor(TensorDict({"policy": obs["actor"]}, batch_size=[N]))
      obs, *_ = env.step(a)
      up = -robot.data.projected_gravity_b[:, 0]
      touch = u.scene[fall_sensor].data.found.sum(-1) > 0
      fell |= touch | (up < math.sin(math.radians(45)))
      if HAS_BOX:
        if VAR:
          e = load_ref_error(u); dropped |= load_dropped(u, GO2_LOAD_MAX_ERROR, GO2_LOAD_MIN_BASE_X)
        else:
          e = box_offset_error(u, GO2_BOX_OFFSET); dropped |= e > GO2_BOX_MAX_ERROR
        box_err += e
      dev_pitch += torch.rad2deg(torch.acos(up.clamp(-1, 1))).abs()
      tq_abs = robot.data.qfrc_actuator.abs()
      tmax = torch.maximum(tmax, tq_abs.max(0).values)
      if 50 <= t < PUSH_STEP:  # quiet standing (1-5 s), alive robots only
        alive = ~fell
        tsum += (tq_abs[alive] / limit).mean(0); tsat += (tq_abs[alive] > 0.9 * limit).float().mean(0); nq += 1
      if foot_site is not None:
        c = robot.data.site_pos_w[:, foot_site, 2] < 0.03
        if prev_c is not None: switches += (c != prev_c).float().sum(-1)
        prev_c = c
  drift = torch.norm(robot.data.root_link_pos_w[:, :2] - p0, dim=1)
  ok = ~fell
  pct = (tmax / limit * 100)
  tq = " ".join(f"{k}{pct[v].max():3.0f}%" for k, v in kinds.items())
  boxs = ""
  if HAS_BOX:
    keep = ok & ~dropped
    mass = u.sim.model.body_mass[:, u.scene["box"].indexing.body_ids[0]]
    bins = [(0.0, 0.7), (0.7, 1.4), (1.4, 9.0)]
    by = "/".join(f"{dropped[(mass >= a) & (mass < b)].float().mean()*100:3.0f}" for a, b in bins)
    if VAR and hasattr(u, "load_shape"):
      by += " box/cyl/sph " + "/".join(f"{dropped[u.load_shape == k].float().mean()*100:3.0f}" for k in range(3))
    boxs = f"box_dropped={dropped.float().mean()*100:5.1f}% (light/mid/heavy {by}%) box_err={box_err[keep].mean()/STEPS*100 if keep.any() else float('nan'):.1f}cm "
  print(f"PUSH={PUSH} {boxs}{ck.split('/')[-2][:26]}/{ck.split('/')[-1]:14s} fell={fell.float().mean()*100:5.1f}% "
        f"drift={drift[ok].mean() if ok.any() else float('nan'):.2f}m "
        f"|pitch-90|={dev_pitch[ok].mean()/STEPS if ok.any() else float('nan'):4.1f}deg "
        f"maxtorque(hind) {tq} front{pct[front].max():3.0f}% "
        f"quiet: mean(hind thigh/calf)={tsum[kinds['thigh']].mean()/nq*100:3.0f}%/{tsum[kinds['calf']].mean()/nq*100:3.0f}% "
        f">90%time(thigh/calf)={tsat[kinds['thigh']].mean()/nq*100:4.1f}%/{tsat[kinds['calf']].mean()/nq*100:4.1f}% "
        f"steps/s={switches[ok].mean()/2/(STEPS*0.02) if ok.any() else float('nan'):.2f}", flush=True)
env.close()
