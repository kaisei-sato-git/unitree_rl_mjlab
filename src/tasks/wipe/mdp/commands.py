"""Front-left foot command: target position + virtual pushing force (RAMBO-style).

Each episode samples
- a target position of the FL foot, in the "yaw frame" (origin at the base
  position projected to the ground, x forward, y left, z = height above ground),
- a force the FL foot should be able to push with, in the same yaw frame.

As in RAMBO (third_party/rambo, rambo_quadruped/qp_env.py) there is no wall in
training: the opposite force (-F) is applied to the FL foot as an external
force. If the foot stays at the target against -F, it can push an object with F.

The robot starts on four legs; the force fades in over the first
``force_ramp_time`` seconds of each episode, and its magnitude grows over
training (``force_curriculum_steps``) so that early training is not dominated by
falls.

MuJoCo applies ``xfrc_applied`` at the body CoM. The foot is a site on the
FL_calf body, so the matching torque r x F (r = foot - calf CoM) is added.
"""

from dataclasses import dataclass

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat


class FootPosForceCommand(CommandTerm):
  cfg: "FootPosForceCommandCfg"

  def __init__(self, cfg: "FootPosForceCommandCfg", env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.site_id = self.robot.find_sites(cfg.foot_site_name)[0][0]
    self.body_id = self.robot.find_bodies(cfg.foot_body_name)[0][0]

    self.pos_cmd = torch.zeros(self.num_envs, 3, device=self.device)
    self.force_cmd = torch.zeros(self.num_envs, 3, device=self.device)
    self.applied_force_w = torch.zeros(self.num_envs, 3, device=self.device)

    self.metrics["foot_pos_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["force_scale"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """[target pos (m, 3), force / force_obs_scale (3)] in the yaw frame."""
    return torch.cat((self.pos_cmd, self.force_cmd / self.cfg.force_obs_scale), dim=1)

  def foot_pos_yaw(self) -> torch.Tensor:
    """Current FL foot position in the yaw frame (z = world height)."""
    foot_w = self.robot.data.site_pos_w[:, self.site_id]
    base_w = self.robot.data.root_link_pos_w
    rel = foot_w - base_w
    rel[:, 2] = foot_w[:, 2]  # flat ground at z = 0
    return quat_apply_inverse(yaw_quat(self.robot.data.root_link_quat_w), rel)

  def foot_pos_error(self) -> torch.Tensor:
    return torch.norm(self.foot_pos_yaw() - self.pos_cmd, dim=1)

  def _curriculum_scale(self) -> float:
    steps = self.cfg.force_curriculum_steps
    if steps <= 0:
      return 1.0
    s = self._env.common_step_counter / steps
    return float(min(1.0, self.cfg.force_curriculum_start + s * (1.0 - self.cfg.force_curriculum_start)))

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    r = self.cfg.ranges
    for i, rng in enumerate((r.pos_x, r.pos_y, r.pos_z)):
      self.pos_cmd[env_ids, i] = torch.empty(n, device=self.device).uniform_(*rng)
    scale = self._curriculum_scale()
    for i, rng in enumerate((r.force_x, r.force_y, r.force_z)):
      self.force_cmd[env_ids, i] = torch.empty(n, device=self.device).uniform_(*rng) * scale
    # Some episodes without force: just hold the foot up.
    zero = torch.rand(n, device=self.device) < self.cfg.rel_zero_force_envs
    self.force_cmd[env_ids[zero]] = 0.0

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # Fade the external force in after each reset.
    t = self._env.episode_length_buf.float() * self._env.step_dt
    fade = torch.clamp(t / self.cfg.force_ramp_time, 0.0, 1.0).unsqueeze(1)
    q_yaw = yaw_quat(self.robot.data.root_link_quat_w)
    force_w = quat_apply(q_yaw, -self.force_cmd) * fade
    if not self.cfg.apply_external_force:
      force_w = torch.zeros_like(force_w)  # e.g. pushing a real wall in evaluation
    self.applied_force_w[:] = force_w

    foot_w = self.robot.data.site_pos_w[:, self.site_id]
    com_w = self.robot.data.body_com_pos_w[:, self.body_id]
    torque_w = torch.cross(foot_w - com_w, force_w, dim=1)
    self.robot.write_external_wrench_to_sim(
      force_w.unsqueeze(1), torque_w.unsqueeze(1), body_ids=[self.body_id]
    )

  def _update_metrics(self) -> None:
    self.metrics["foot_pos_error"] = self.foot_pos_error()
    self.metrics["force_scale"][:] = self._curriculum_scale()

  def _debug_vis_impl(self, visualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    q_yaw = yaw_quat(self.robot.data.root_link_quat_w)
    base_w = self.robot.data.root_link_pos_w.clone()
    base_w[:, 2] = 0.0
    target_w = (base_w + quat_apply(q_yaw, self.pos_cmd)).cpu().numpy()
    foot_w = self.robot.data.site_pos_w[:, self.site_id].cpu().numpy()
    force_w = self.applied_force_w.cpu().numpy()
    push_w = quat_apply(q_yaw, self.force_cmd).cpu().numpy()
    for i in env_indices:
      visualizer.add_sphere(target_w[i], 0.03, (0.1, 0.8, 0.2, 0.7))
      if self.cfg.apply_external_force:
        # Red arrow: external force on the foot (1 cm per N: 30 N = 0.3 m).
        visualizer.add_arrow(foot_w[i], foot_w[i] + force_w[i] * 0.01, (0.9, 0.1, 0.1, 0.9))
      else:
        # Blue arrow: commanded pushing force (only observed, not applied).
        visualizer.add_arrow(foot_w[i], foot_w[i] + push_w[i] * 0.01, (0.1, 0.3, 0.9, 0.9))


@dataclass(kw_only=True)
class FootPosForceCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  foot_site_name: str = "FL"
  foot_body_name: str = "FL_calf"
  # Seconds after a reset over which the external force fades in.
  force_ramp_time: float = 1.0
  # Force magnitude grows from start*range to the full range over this many
  # env steps (common_step_counter; 24 per iteration). 0 = full from the start.
  force_curriculum_steps: int = 24 * 500
  force_curriculum_start: float = 0.2
  rel_zero_force_envs: float = 0.2
  force_obs_scale: float = 30.0
  # False: the force is only commanded (observed), not applied (wall tests).
  apply_external_force: bool = True

  @dataclass
  class Ranges:
    pos_x: tuple[float, float] = (0.19, 0.5)
    pos_y: tuple[float, float] = (0.0, 0.2)
    pos_z: tuple[float, float] = (0.05, 0.4)
    force_x: tuple[float, float] = (-30.0, 30.0)
    force_y: tuple[float, float] = (-30.0, 30.0)
    force_z: tuple[float, float] = (-30.0, 30.0)

  ranges: Ranges

  def build(self, env: ManagerBasedRlEnv) -> FootPosForceCommand:
    return FootPosForceCommand(self, env)
