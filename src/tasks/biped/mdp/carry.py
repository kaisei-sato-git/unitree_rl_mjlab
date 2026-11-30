"""Box carrying on the front legs while standing on the hind legs.

The box is a separate free-floating entity ("box"). At reset it is placed on
the front thighs at a fixed offset in the robot base frame, with the base
orientation. Its mass is randomized uniformly per episode (unknown to the
policy).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
)

from .rewards import base_high_up, is_biped_standing

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _uniform(lo: float, hi: float, n: int, device) -> torch.Tensor:
  return torch.rand(n, device=device) * (hi - lo) + lo


def reset_robot_and_box(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  box_offset: tuple[float, float, float],
  robot_name: str = "robot",
  box_name: str = "box",
) -> None:
  """Reset the robot root like reset_root_state_uniform, then put the box on it.

  Orientation = default * (roll, then pitch, then world yaw), as in
  reset_root_state_uniform. The box gets the base orientation and sits at
  base_pos + R_base @ box_offset, with zero velocity.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  robot: Entity = env.scene[robot_name]
  box: Entity = env.scene[box_name]
  n, dev = len(env_ids), env.device
  r = {k: pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")}

  root = robot.data.default_root_state[env_ids].clone()
  pos = root[:, 0:3] + env.scene.env_origins[env_ids]
  pos[:, 0] += _uniform(*r["x"], n, dev)
  pos[:, 1] += _uniform(*r["y"], n, dev)
  pos[:, 2] += _uniform(*r["z"], n, dev)
  delta = quat_from_euler_xyz(
    _uniform(*r["roll"], n, dev), _uniform(*r["pitch"], n, dev), _uniform(*r["yaw"], n, dev)
  )
  quat = quat_mul(root[:, 3:7], delta)
  zeros = torch.zeros(n, 6, device=dev)
  robot.write_root_state_to_sim(torch.cat([pos, quat, zeros], dim=-1), env_ids=env_ids)

  off = torch.tensor(box_offset, device=dev).expand(n, 3)
  box_pos = pos + quat_apply(quat, off)
  box.write_root_state_to_sim(torch.cat([box_pos, quat, zeros], dim=-1), env_ids=env_ids)


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def box_mass_uniform(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mass_range: tuple[float, float],
  asset_cfg: SceneEntityCfg,
) -> None:
  """Set the box mass uniformly in mass_range; inertia scales with the mass."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  box: Entity = env.scene[asset_cfg.name]
  bid = box.indexing.body_ids[0]
  model = env.sim.model
  default_mass = env.sim.get_default_field("body_mass")[bid]
  default_inertia = env.sim.get_default_field("body_inertia")[bid]
  mass = _uniform(*mass_range, len(env_ids), env.device)
  model.body_mass[env_ids, bid] = mass
  model.body_inertia[env_ids, bid] = default_inertia * (mass / default_mass)[:, None]


def box_offset_error(
  env: ManagerBasedRlEnv,
  box_offset: tuple[float, float, float],
  robot_name: str = "robot",
  box_name: str = "box",
) -> torch.Tensor:
  """Distance [m] of the box from its holding position, in the base frame."""
  robot: Entity = env.scene[robot_name]
  box: Entity = env.scene[box_name]
  rel_w = box.data.root_link_pos_w - robot.data.root_link_pos_w
  rel_b = quat_apply_inverse(robot.data.root_link_quat_w, rel_w)
  off = torch.tensor(box_offset, device=env.device)
  return torch.norm(rel_b - off, dim=1)


def box_held(
  env: ManagerBasedRlEnv,
  box_offset: tuple[float, float, float],
  std: float,
  min_height: float,
  height_std: float,
  min_pitch_deg: float = 70.0,
) -> torch.Tensor:
  """exp(-err^2 / std^2) of the box offset error, gated by standing."""
  err = box_offset_error(env, box_offset)
  held = torch.exp(-torch.square(err) / std**2)
  return held * base_high_up(env, min_height, height_std, min_pitch_deg)


def box_dropped(
  env: ManagerBasedRlEnv, box_offset: tuple[float, float, float], max_error: float
) -> torch.Tensor:
  """Terminate when the box is farther than max_error from its holding position."""
  return box_offset_error(env, box_offset) > max_error


def is_standing_with_box(
  env: ManagerBasedRlEnv,
  min_height: float,
  min_pitch_deg: float,
  box_offset: tuple[float, float, float],
  max_error: float,
) -> torch.Tensor:
  """1 when standing (see is_biped_standing) and the box is still held."""
  held = box_offset_error(env, box_offset) <= max_error
  return is_biped_standing(env, min_height, min_pitch_deg) * held.float()
