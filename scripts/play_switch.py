"""Play a Go2 walking policy and a fall-recovery policy with automatic switching.

A small state machine picks the policy every control step (50 Hz):

  WALK    -> RECOVER  when the trunk tilts more than `fall_tilt_deg`.
  RECOVER -> WALK     when the trunk is upright (< `stand_tilt_deg`), the joints
                      are close to the default standing pose and the trunk is
                      calm, continuously for `stand_hold_s` seconds.

Both policies were trained with the same robot, joint order, PD gains and
observation functions. They differ only in:
  - observations: walking adds the velocity command (3) and gait phase (2),
  - action scale: walking 0.25, recovery 0.5 (target = default + scale * action).
The environment always receives actions in the walking scale, so the recovery
action is multiplied by 0.5 / 0.25 = 2 and the "last action" in the recovery
observation is divided by 2.

Usage (viser 3D view at http://localhost:8080):
  python scripts/play_switch.py
  python scripts/play_switch.py --task Unitree-GO2-Rough-Blind-Stairs
Headless self-test (knocks the robot over and prints the mode changes):
  python scripts/play_switch.py --headless-steps 600
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from tensordict import TensorDict

# Best blind rough-terrain policy so far (Stairs15-V15 run, 2026-11-30): climbs
# 10 cm steps (87% at 1.2 m/s), descends 15 cm steps.
WALK_CKPT = (
  "logs/rsl_rl/go2_velocity/2026-11-30_13-58-27_stairs15v15_4096_from10000_it14000/"
  "model_10600.pt"
)
RECOVERY_CKPT = (
  "logs/rsl_rl/go2_recovery/2026-11-29_21-57-22_rec4096_it2000/model_1999.pt"
)
WALK_ACTION_SCALE = 0.25
RECOVERY_ACTION_SCALE = 0.5
RECOVERY_OBS_TERMS = (
  "base_ang_vel",
  "projected_gravity",
  "joint_pos",
  "joint_vel",
  "actions",
)
WALK, RECOVER = 0, 1
MODE_NAMES = {WALK: "WALK (歩行)", RECOVER: "RECOVER (起き上がり)"}


@dataclass(frozen=True)
class SwitchConfig:
  task: str = "Unitree-GO2-Rough-Blind-Lenient"
  """Task whose play config provides the terrain and the walking observations."""
  walk_checkpoint: str = WALK_CKPT
  recovery_checkpoint: str = RECOVERY_CKPT
  fall_tilt_deg: float = 70.0
  stand_tilt_deg: float = 15.0
  stand_pose_err: float = 0.25
  """Max mean |joint_pos - default| [rad] to count as standing."""
  stand_ang_vel: float = 1.0
  """Max trunk angular speed [rad/s] to count as standing."""
  stand_hold_s: float = 0.5
  headless_steps: int = 0
  """If > 0, run this many steps without a viewer and print mode changes."""
  device: str | None = None


def load_actor(path: str, device: str):
  """Rebuild the rsl-rl MLP actor from a checkpoint (no env needed)."""
  from rsl_rl.models import MLPModel

  state = torch.load(path, map_location=device, weights_only=False)
  sd = state["actor_state_dict"]
  linear = sorted(
    (k for k in sd if k.startswith("mlp.") and k.endswith(".weight")),
    key=lambda k: int(k.split(".")[1]),
  )
  obs_dim = sd[linear[0]].shape[1]
  hidden = tuple(sd[k].shape[0] for k in linear[:-1])
  act_dim = sd[linear[-1]].shape[0]
  dummy = TensorDict({"policy": torch.zeros(1, obs_dim)}, batch_size=[1])
  model = MLPModel(
    dummy,
    {"actor": ["policy"]},
    "actor",
    act_dim,
    hidden_dims=hidden,
    activation="elu",
    obs_normalization=True,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
  )
  model.load_state_dict(sd, strict=True)
  model.to(device).eval()
  return model, obs_dim


class SwitchingPolicy:
  """Callable policy for the mjlab viewers: obs TensorDict -> actions."""

  def __init__(self, env, cfg: SwitchConfig, device: str) -> None:
    self.env = env  # RslRlVecEnvWrapper
    self.cfg = cfg
    self.device = device
    self.walk, walk_dim = load_actor(cfg.walk_checkpoint, device)
    self.recover, rec_dim = load_actor(cfg.recovery_checkpoint, device)

    # Column slices of each term in the walking "actor" observation.
    om = env.unwrapped.observation_manager
    names = om.active_terms["actor"]
    dims = [int(math.prod(d)) for d in om.group_obs_term_dim["actor"]]
    assert sum(dims) == walk_dim, (names, dims, walk_dim)
    self.slices, start = {}, 0
    for n, d in zip(names, dims, strict=True):
      self.slices[n] = slice(start, start + d)
      start += d
    assert sum(dims[names.index(n)] for n in RECOVERY_OBS_TERMS) == rec_dim

    self.robot = env.unwrapped.scene["robot"]
    self.step_dt = env.unwrapped.step_dt
    n = env.num_envs
    self.mode = torch.full((n,), WALK, dtype=torch.long, device=device)
    self.stand_count = torch.zeros(n, dtype=torch.long, device=device)
    self.knock_requested = False
    self.on_mode_change = None  # Optional callback(mode_of_env0: int).
    self.switch_log: list[tuple[int, str]] = []
    self.t = 0

  def reset(self) -> None:
    self.mode[:] = WALK
    self.stand_count[:] = 0
    self._notify()

  def knock_over(self) -> None:
    self.knock_requested = True

  def _apply_knock(self) -> None:
    # Instantaneous kick: sideways + upward velocity and a fast roll.
    vel = self.robot.data.root_link_vel_w.clone()
    vel[:, 1] += 1.0
    vel[:, 2] += 1.5
    vel[:, 3] += 14.0
    self.robot.write_root_link_velocity_to_sim(vel)

  def _notify(self) -> None:
    if self.on_mode_change is not None:
      self.on_mode_change(int(self.mode[0]))

  @torch.no_grad()
  def __call__(self, obs: TensorDict) -> torch.Tensor:
    if self.knock_requested:
      self.knock_requested = False
      self._apply_knock()

    actor = obs["actor"]
    gz = actor[:, self.slices["projected_gravity"]][:, 2]
    tilt = torch.rad2deg(torch.acos((-gz).clamp(-1.0, 1.0)))
    pose_err = actor[:, self.slices["joint_pos"]].abs().mean(dim=1)
    ang_speed = actor[:, self.slices["base_ang_vel"]].norm(dim=1)

    old = self.mode.clone()
    fallen = tilt > self.cfg.fall_tilt_deg
    self.mode[(self.mode == WALK) & fallen] = RECOVER
    standing = (
      (tilt < self.cfg.stand_tilt_deg)
      & (pose_err < self.cfg.stand_pose_err)
      & (ang_speed < self.cfg.stand_ang_vel)
    )
    self.stand_count = torch.where(
      standing & (self.mode == RECOVER), self.stand_count + 1, 0
    )
    hold = round(self.cfg.stand_hold_s / self.step_dt)
    self.mode[(self.mode == RECOVER) & (self.stand_count >= hold)] = WALK
    if bool((old != self.mode).any()):
      self.switch_log.append((self.t, MODE_NAMES[int(self.mode[0])]))
      self._notify()

    # Walking action (walking scale).
    a_walk = self.walk(TensorDict({"policy": actor}, batch_size=actor.shape[:1]))
    # Recovery observation: drop command/phase, express last action in its scale.
    parts = []
    for n in RECOVERY_OBS_TERMS:
      x = actor[:, self.slices[n]]
      if n == "actions":
        x = x * (WALK_ACTION_SCALE / RECOVERY_ACTION_SCALE)
      parts.append(x)
    rec_obs = torch.cat(parts, dim=1)
    a_rec = self.recover(TensorDict({"policy": rec_obs}, batch_size=actor.shape[:1]))
    a_rec = a_rec * (RECOVERY_ACTION_SCALE / WALK_ACTION_SCALE)

    self.t += 1
    return torch.where((self.mode == RECOVER).unsqueeze(1), a_rec, a_walk)


def main() -> None:
  import mjlab
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.torch import configure_torch_backends

  cfg = tyro.cli(SwitchConfig, config=mjlab.TYRO_FLAGS)
  torch.set_num_threads(1)
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(cfg.task, play=True)
  env_cfg.terminations = {}  # Falls are handled by the recovery policy.
  env_cfg.scene.num_envs = 1
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=device), clip_actions=None
  )
  policy = SwitchingPolicy(env, cfg, device)

  try:
    if cfg.headless_steps > 0:
      run_headless(env, policy, cfg.headless_steps)
    else:
      run_viser(env, policy)
  finally:
    env.close()


def run_headless(env, policy: SwitchingPolicy, steps: int) -> None:
  obs = env.get_observations()
  knock_at = {100, 400}
  for i in range(steps):
    if i in knock_at:
      print(f"[step {i}] knock over")
      policy.knock_over()
    actions = policy(obs)
    obs, *_ = env.step(actions)
    if i % 50 == 0:
      gz = obs["actor"][0, policy.slices["projected_gravity"]][2]
      tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(gz)))))
      print(f"[step {i}] mode={MODE_NAMES[int(policy.mode[0])]} tilt={tilt:.0f}deg")
  print("mode changes (step, new mode):", policy.switch_log)


def run_viser(env, policy: SwitchingPolicy) -> None:
  import viser
  from mjlab.viewer import ViserPlayViewer

  server = viser.ViserServer(label="go2-walk-recover")
  with server.gui.add_folder("Walk / Recover"):
    mode_html = server.gui.add_html("")
    knock = server.gui.add_button("Knock over (倒す)")

  def show(mode: int) -> None:
    color = "#2e7d32" if mode == WALK else "#c62828"
    mode_html.content = (
      f'<div style="font-size:1.1em;padding:4px">モード: '
      f'<b style="color:{color}">{MODE_NAMES[mode]}</b></div>'
    )

  @knock.on_click
  def _(_) -> None:
    policy.knock_over()

  policy.on_mode_change = show
  show(WALK)
  ViserPlayViewer(env, policy, viser_server=server).run()


if __name__ == "__main__":
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  main()
