"""Wall test for Unitree-GO2-Wipe-Stand: push a real wall instead of the virtual force.

A fixed wall (mocap box) stands in front of every robot (facing +x, front face at
WALL_X m from the base). The virtual external force is switched off; the policy
only *observes* the commanded force F = (F, 0, 0) (into the wall) and a foot
target on the wall face (+ DEPTH m behind it). Robots are split into 4 groups
with F = 0, 10, 20, 30 N. The command is constant from the start (as in
training), so each robot lifts the FL foot from four legs onto the wall.
WIPE=1: after 3 s the target slides along the wall (y and z sine waves, 4 s
period) to imitate wiping.

Prints per group, averaged over t = 3-10 s (robots that did not fall):
% fallen, % of time the FL foot touches the wall, measured wall force normal
(along x) [N] mean / std over time, in-plane (y, z) foot error [cm], base drift
from the start [cm] (x = towards the wall).
Usage: [WALL_X=0.40 DEPTH=0.0 WIPE=0] python scripts/eval_wipe_wall.py <ckpt.pt>
"""
import math, os, sys
from pathlib import Path
import mujoco
import torch
from tensordict import TensorDict
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import mjlab.tasks  # noqa
import src.tasks  # noqa
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_env_cfg
from play_switch import load_actor
torch.set_num_threads(1)
dev = "cuda:0"
N = 256
STEPS, T0 = 500, 150  # 10 s; statistics from 3 s
WALL_X = float(os.environ.get("WALL_X", "0.40"))
DEPTH = float(os.environ.get("DEPTH", "0.0"))
WIPE = os.environ.get("WIPE", "0") == "1"
FORCES = (0.0, 10.0, 20.0, 30.0)
FOOT_R = 0.022  # foot sphere radius
TY, TZ = 0.142, 0.20  # target on the wall (hip line, 20 cm high)
WALL_HALF = (0.02, 0.6, 0.4)


def wall_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="wall")
  body.add_geom(name="wall_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=WALL_HALF,
                friction=(0.8, 0.005, 0.0001), rgba=(0.6, 0.7, 0.9, 0.6))
  return spec


cfg = load_env_cfg("Unitree-GO2-Wipe-Stand", play=True)
cfg.seed = 0
cfg.scene.num_envs = N
cfg.episode_length_s = 1e6
cfg.terminations = {}
cfg.commands["foot"].apply_external_force = False
rb = cfg.events["reset_base"].params["pose_range"]
rb["x"] = (0.0, 0.0); rb["y"] = (0.0, 0.0); rb["yaw"] = (0.0, 0.0)
cfg.scene.entities["wall"] = EntityCfg(spec_fn=wall_spec)
cfg.scene.sensors = cfg.scene.sensors + (
  ContactSensorCfg(
    name="fl_wall",
    primary=ContactMatch(mode="geom", pattern="FL_foot_collision", entity="robot"),
    secondary=ContactMatch(mode="geom", pattern="wall_geom", entity="wall"),
    fields=("found", "force"), reduce="netforce", num_slots=1),
)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
u = env.unwrapped
robot, wall = u.scene["robot"], u.scene["wall"]
cmd = u.command_manager.get_term("foot")
group = torch.arange(N, device=dev) // (N // len(FORCES))
F = torch.tensor(FORCES, device=dev)[group]

actor, _ = load_actor(str(REPO / sys.argv[1]) if not sys.argv[1].startswith("/") else sys.argv[1], dev)
torch.manual_seed(0)
obs, _ = env.reset()
origin = u.scene.env_origins
pose = torch.zeros(N, 7, device=dev)
pose[:, :3] = origin + torch.tensor([WALL_X + WALL_HALF[0], 0.0, WALL_HALF[2]], device=dev)
pose[:, 3] = 1.0
# (write_mocap_pose_to_sim fails with env_ids=None in mjlab 1.6.0: shape mismatch)
mid = wall.indexing.mocap_id
u.sim.data.mocap_pos[:, mid] = pose[:, :3]
u.sim.data.mocap_quat[:, mid] = pose[:, 3:7]
u.sim.forward()
p0 = robot.data.root_link_pos_w[:, :2].clone()


def set_cmd(t: int) -> None:
  ty, tz = TY, TZ
  if WIPE and t >= T0:
    ph = 2 * math.pi * (t - T0) * u.step_dt / 4.0
    ty, tz = TY + 0.06 * math.sin(ph), TZ + 0.08 * math.sin(2 * ph)
  base_x = robot.data.root_link_pos_w[:, 0] - origin[:, 0]
  # Target in the yaw frame (origin = base): wall face - base x - foot radius + depth.
  cmd.pos_cmd[:, 0] = WALL_X - base_x - FOOT_R + DEPTH
  cmd.pos_cmd[:, 1] = ty
  cmd.pos_cmd[:, 2] = tz
  cmd.force_cmd[:] = 0.0
  cmd.force_cmd[:, 0] = F
  return ty, tz


fell = torch.zeros(N, dtype=torch.bool, device=dev)
touch_n = torch.zeros(N, device=dev); fx_sum = torch.zeros(N, device=dev); fx_sq = torch.zeros(N, device=dev)
eyz = torch.zeros(N, device=dev)
with torch.no_grad():
  set_cmd(0)
  obs = env.get_observations()
  for t in range(STEPS):
    a = actor(TensorDict({"policy": obs["actor"]}, batch_size=[N]))
    obs, *_ = env.step(a)
    ty, tz = set_cmd(t + 1)
    obs = env.get_observations()  # observation with the updated command
    touch = u.scene["nonfoot_ground_touch"].data.found.reshape(N, -1).sum(-1) > 0
    fell |= touch | (robot.data.projected_gravity_b[:, 2] > -math.cos(math.radians(50)))
    if t >= T0:
      s = u.scene["fl_wall"].data
      c = s.found.reshape(N, -1)[:, 0] > 0
      fx = s.force.reshape(N, -1, 3)[:, 0, 0].abs() * c.float()
      touch_n += c.float(); fx_sum += fx; fx_sq += fx * fx
      foot = cmd.foot_pos_yaw()
      eyz += torch.sqrt((foot[:, 1] - ty) ** 2 + (foot[:, 2] - tz) ** 2)
n = STEPS - T0
ok = ~fell
mean = fx_sum / n
std = torch.sqrt((fx_sq / n - mean**2).clamp(min=0))
d = robot.data.root_link_pos_w[:, :2] - p0
print(f"WALL_X {WALL_X} DEPTH {DEPTH} WIPE {int(WIPE)}  ({Path(sys.argv[1]).name})")
print(" F_cmd  fall%  touch%  wall_force_N(mean/std)  yz_err_cm  drift_x_cm drift_y_cm")
for g, f in enumerate(FORCES):
  m = (group == g)
  k = m & ok
  print(f" {f:5.0f} {fell[m].float().mean()*100:6.1f} {touch_n[k].mean()/n*100:7.1f}   {mean[k].mean():6.1f} / {std[k].mean():4.1f}"
        f"          {eyz[k].mean()/n*100:6.2f}   {d[k, 0].mean()*100:7.1f}   {d[k, 1].mean()*100:7.1f}")
env.close()
