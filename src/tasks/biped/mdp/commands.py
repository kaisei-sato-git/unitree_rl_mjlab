"""Velocity command with a hold (catch) period at the start of each episode.

For the first U(hold_time_range) seconds after a reset the command is zero, so
the policy first catches the falling load and stabilizes; afterwards the usual
random velocity commands (resampled every resampling_time_range, a fraction
rel_standing_envs of them zero) are active. The policy observes the command,
so it can tell when to start walking.
"""

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from src.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)


class HoldThenVelocityCommand(UniformVelocityCommand):
  cfg: "HoldThenVelocityCommandCfg"

  def __init__(self, cfg: "HoldThenVelocityCommandCfg", env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.hold_time = torch.zeros(self.num_envs, device=self.device)
    self.metrics["holding"] = torch.zeros(self.num_envs, device=self.device)

  def reset(self, env_ids):
    extras = super().reset(env_ids)
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    self.hold_time[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(
      *self.cfg.hold_time_range
    )
    return extras

  def _holding(self) -> torch.Tensor:
    t = self._env.episode_length_buf.float() * self._env.step_dt
    return t < self.hold_time

  @property
  def command(self) -> torch.Tensor:
    # Mask instead of overwriting vel_command_b: the command sampled at reset
    # must still be there when the hold ends (overwriting it kept the command
    # at zero until the next resample, 3-6 s later).
    return self.vel_command_b * (~self._holding()).float().unsqueeze(1)

  def _update_metrics(self) -> None:
    super()._update_metrics()
    self.metrics["holding"] = self._holding().float()


@dataclass(kw_only=True)
class HoldThenVelocityCommandCfg(UniformVelocityCommandCfg):
  hold_time_range: tuple[float, float] = (1.5, 3.0)

  def build(self, env: ManagerBasedRlEnv) -> HoldThenVelocityCommand:
    return HoldThenVelocityCommand(self, env)
