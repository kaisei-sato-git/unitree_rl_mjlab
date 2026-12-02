"""Wall test command for viewing (same setup as scripts/eval_wipe_wall.py).

A wall (mocap entity "wall") stands wall_x m in front of each robot's start
position (robots start facing +x). The virtual force is NOT applied; the policy
only observes the commanded force F = (F, 0, 0) into the wall, with F chosen by
the env index from force_choices (env 0: 0 N, env 1: 10 N, ...). The foot target
is on the wall face (+ depth). With wipe=True the target slides along the wall
after wipe_start s (y +-6 cm, z +-8 cm, period 4 s).
"""

import math
from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv

from .commands import FootPosForceCommand, FootPosForceCommandCfg

FOOT_R = 0.022


class WallTestCommand(FootPosForceCommand):
  cfg: "WallTestCommandCfg"

  def __init__(self, cfg: "WallTestCommandCfg", env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.wall = env.scene[cfg.wall_entity]
    choices = torch.tensor(cfg.force_choices, device=self.device)
    self.f_mag = choices[torch.arange(self.num_envs, device=self.device) % len(choices)]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.force_cmd[env_ids] = 0.0
    self.force_cmd[env_ids, 0] = self.f_mag[env_ids]
    self._set_target(env_ids)

  def _set_target(self, env_ids) -> None:
    origin = self._env.scene.env_origins
    base_x = self.robot.data.root_link_pos_w[:, 0] - origin[:, 0]
    t = self._env.episode_length_buf.float() * self._env.step_dt
    ty = torch.full_like(t, self.cfg.target_y)
    tz = torch.full_like(t, self.cfg.target_z)
    if self.cfg.wipe:
      ph = 2 * math.pi * torch.clamp(t - self.cfg.wipe_start, min=0.0) / 4.0
      on = (t >= self.cfg.wipe_start).float()
      ty = ty + on * 0.06 * torch.sin(ph)
      tz = tz + on * 0.08 * torch.sin(2 * ph)
    self.pos_cmd[env_ids, 0] = (self.cfg.wall_x - base_x - FOOT_R + self.cfg.depth)[env_ids]
    self.pos_cmd[env_ids, 1] = ty[env_ids]
    self.pos_cmd[env_ids, 2] = tz[env_ids]

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # Place the wall (every step: cheap, survives resets).
    mid = self.wall.indexing.mocap_id
    pos = self._env.scene.env_origins.clone()
    pos[:, 0] += self.cfg.wall_x + self.cfg.wall_half[0]
    pos[:, 2] += self.cfg.wall_half[2]
    self._env.sim.data.mocap_pos[:, mid] = pos
    self._set_target(slice(None) if env_ids is None else env_ids)
    super()._update_command(env_ids)


@dataclass(kw_only=True)
class WallTestCommandCfg(FootPosForceCommandCfg):
  apply_external_force: bool = False
  wall_entity: str = "wall"
  wall_x: float = 0.40
  wall_half: tuple[float, float, float] = (0.02, 0.6, 0.4)
  depth: float = 0.0
  target_y: float = 0.142
  target_z: float = 0.20
  force_choices: tuple[float, ...] = (0.0, 10.0, 20.0, 30.0)
  wipe: bool = False
  wipe_start: float = 3.0

  def build(self, env: ManagerBasedRlEnv) -> WallTestCommand:
    return WallTestCommand(self, env)
