"""Stand-up task: rise from the quadruped stance onto the hind legs.

The real robot starts on four legs, so the biped policies need a way into the
hind-leg stance (notes/mjlab/12_sim2sim_deploy.md). A fraction of the resets
puts the robot in the quadruped default stance; the rest keep the biped reset.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.utils.lab_api.math import quat_from_euler_xyz

from .carry import _uniform
from .landing import _joint_targets

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def reset_quad_stance(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  joint_pos: dict[str, float],
  quad_prob: float,
  mid_prob: float = 0.0,
  mid_pitch_deg: tuple[float, float] = (15.0, 65.0),
  biped_joint_pos: dict[str, float] | None = None,
  biped_pitch_deg: float = 80.0,
  joint_noise: float = 0.05,
  tilt_deg: float = 3.0,
  xy: float = 0.5,
  foot_clearance: float = 0.023,
  robot_name: str = "robot",
) -> None:
  """With probability quad_prob, put the robot on four legs (level, at rest);
  with probability mid_prob, part-way up (reverse curriculum): base pitched
  nose-up by U(mid_pitch_deg), joints interpolated between joint_pos and
  biped_joint_pos by pitch / biped_pitch_deg. The rest keep the biped reset.

  Joints = joint_pos (quadruped default) + U(+-joint_noise); base level with a
  random heading and +-tilt_deg roll/pitch, lowered so the lowest foot center is
  foot_clearance above the ground (the foot sphere radius is ~0.022 m).
  Runs after the biped reset events, overriding them for the chosen envs.
  """
  robot = env.scene[robot_name]
  dev = env.device
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=dev)
  u = torch.rand(len(env_ids), device=dev)
  pick = u < quad_prob + mid_prob
  ids = env_ids[pick]
  m = len(ids)
  if m == 0:
    return
  mid = (u[pick] >= quad_prob).float()
  pitch = mid * _uniform(*mid_pitch_deg, m, dev)  # nose-up [deg], 0 for quad
  s = (pitch / biped_pitch_deg)[:, None]
  q_quad = _joint_targets(robot, joint_pos, dev)
  q_biped = _joint_targets(robot, biped_joint_pos or joint_pos, dev)
  q = (1 - s) * q_quad + s * q_biped
  q += (torch.rand_like(q) * 2 - 1) * joint_noise
  lim = robot.data.soft_joint_pos_limits[ids]
  q = torch.clamp(q, lim[..., 0], lim[..., 1])
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)

  t = math.radians(tilt_deg)
  rs = torch.zeros(m, 13, device=dev)
  rs[:, 0] = env.scene.env_origins[ids, 0] + _uniform(-xy, xy, m, dev)
  rs[:, 1] = env.scene.env_origins[ids, 1] + _uniform(-xy, xy, m, dev)
  rs[:, 2] = env.scene.env_origins[ids, 2] + 0.40
  rs[:, 3:7] = quat_from_euler_xyz(  # negative pitch = nose up
    _uniform(-t, t, m, dev),
    _uniform(-t, t, m, dev) - torch.deg2rad(pitch),
    _uniform(-math.pi, math.pi, m, dev),
  )
  robot.write_root_state_to_sim(rs, env_ids=ids)
  env.sim.forward()
  if not hasattr(env, "_standup_foot_gids"):
    env._standup_foot_gids, _ = robot.find_geoms((r"[FR][LR]_foot_collision",))
  fz = robot.data.geom_pos_w[ids][:, env._standup_foot_gids, 2].min(dim=1).values
  rs[:, 2] -= fz - env.scene.env_origins[ids, 2] - foot_clearance
  robot.write_root_state_to_sim(rs, env_ids=ids)
  env.sim.forward()


def front_feet_on_ground(
  env: ManagerBasedRlEnv,
  height: float = 0.035,
  robot_name: str = "robot",
) -> torch.Tensor:
  """Number of front feet (0-2) whose center is below `height` (foot sphere
  radius ~0.022 m), i.e. touching the ground. Used as a penalty so that the
  "sitting" pose (base ~40 deg, front feet planted) is not a resting point."""
  robot = env.scene[robot_name]
  if not hasattr(env, "_standup_front_foot_gids"):
    env._standup_front_foot_gids, _ = robot.find_geoms((r"F[LR]_foot_collision",))
  z = robot.data.geom_pos_w[:, env._standup_front_foot_gids, 2] - env.scene.env_origins[:, None, 2]
  return (z < height).float().sum(dim=1)
