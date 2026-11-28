"""Rewards for the fall recovery task.

The rewards are staged so the policy first rights itself, then raises the
base, and finally settles into the default standing pose:

  upright  ->  base height (gated by upright)  ->  standing pose (gated by both)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def upright(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """1 when the base is level, 0 when upside down.

  projected_gravity_b[:, 2] is -1 when upright and +1 when upside down.
  Squared so that the reward grows faster near the upright pose.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square((1.0 - asset.data.projected_gravity_b[:, 2]) / 2.0)


def base_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Base height above the env origin (flat ground)."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def base_height_upright(
  env: ManagerBasedRlEnv,
  target_height: float,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """exp(-(h - target)^2 / std^2), only counted while the base is upright."""
  height = base_height(env, asset_cfg)
  height_term = torch.exp(-torch.square(height - target_height) / std**2)
  return height_term * upright(env, asset_cfg)


def standing_pose(
  env: ManagerBasedRlEnv,
  target_height: float,
  height_std: float,
  pose_std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Joints close to the default pose, only counted while standing up."""
  asset: Entity = env.scene[asset_cfg.name]
  error = asset.data.joint_pos - asset.data.default_joint_pos
  pose_term = torch.exp(-torch.mean(torch.square(error), dim=1) / pose_std**2)
  return pose_term * base_height_upright(env, target_height, height_std, asset_cfg)


def is_standing(
  env: ManagerBasedRlEnv,
  min_height: float,
  max_tilt_cos: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """1 when the base is high enough and nearly level (used as a success metric).

  max_tilt_cos: required -projected_gravity_b[:, 2], e.g. cos(20 deg) = 0.94.
  """
  asset: Entity = env.scene[asset_cfg.name]
  level = -asset.data.projected_gravity_b[:, 2] >= max_tilt_cos
  high = base_height(env, asset_cfg) >= min_height
  return (level & high).float()
