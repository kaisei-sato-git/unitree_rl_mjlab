"""Rewards for hind-leg bipedal standing / walking.

The robot stands on its hind feet with the base pitched nose-up, so the base
x axis (forward when walking on four legs) points to the sky and the belly
(base -z axis) faces the walking direction.

Rewards are staged (each stage is multiplied by the previous one) so the policy
cannot collect later rewards without first standing up (prior work: TWiRL,
CyberDog2 bipedal motions; without gating, policies sat on their shins):

  body_up  ->  base height (gated by body_up)  ->  velocity tracking /
  front-leg pose (gated by both)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def body_up(
  env: ManagerBasedRlEnv,
  min_pitch_deg: float = 70.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """How much the base x axis points up. 1 when pitched >= min_pitch_deg.

  u = -projected_gravity_b[:, 0] = sin(pitch up): -1 nose down, 0 level, 1 nose
  straight up. Linear in (1 + u) and squared (grows faster near upright),
  saturated at min_pitch_deg so that 70-90 deg (and leaning slightly back) all
  get the full reward.
  """
  asset: Entity = env.scene[asset_cfg.name]
  u = -asset.data.projected_gravity_b[:, 0]
  u_min = math.sin(math.radians(min_pitch_deg))
  return torch.square(torch.clamp((1.0 + u) / (1.0 + u_min), max=1.0))


def base_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Base height above the env origin (flat ground)."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def base_high_up(
  env: ManagerBasedRlEnv,
  min_height: float,
  std: float,
  min_pitch_deg: float = 70.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """1 when the base is above min_height (one-sided Gaussian), gated by body_up."""
  shortfall = torch.clamp(min_height - base_height(env, asset_cfg), min=0.0)
  height_term = torch.exp(-torch.square(shortfall) / std**2)
  return height_term * body_up(env, min_pitch_deg, asset_cfg)


def _belly_heading(asset: Entity) -> torch.Tensor:
  """Unit horizontal vector of the base -z axis (walking direction), [B, 2]."""
  belly_b = torch.zeros_like(asset.data.root_link_pos_w)
  belly_b[:, 2] = -1.0
  belly_w = quat_apply(asset.data.root_link_quat_w, belly_b)[:, :2]
  return belly_w / torch.clamp(torch.norm(belly_w, dim=1, keepdim=True), min=1e-6)


def biped_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Base velocity in the biped heading frame: (forward, left, yaw rate), [B, 3].

  forward = belly direction projected on the ground, left = z x forward.
  """
  asset: Entity = env.scene["robot"]
  fwd = _belly_heading(asset)
  left = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=1)
  v = asset.data.root_link_lin_vel_w[:, :2]
  return torch.stack(
    [
      torch.sum(v * fwd, dim=1),
      torch.sum(v * left, dim=1),
      asset.data.root_link_ang_vel_w[:, 2],
    ],
    dim=1,
  )


def track_biped_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  lin_std: float,
  ang_std: float,
  min_height: float,
  height_std: float,
  min_pitch_deg: float = 70.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track (forward, left, yaw rate) in the biped heading frame, gated by standing.

  With a zero command this rewards standing still in place.
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None
  vel = biped_velocity(env)
  lin_err = torch.sum(torch.square(command[:, :2] - vel[:, :2]), dim=1)
  ang_err = torch.square(command[:, 2] - vel[:, 2])
  track = torch.exp(-lin_err / lin_std**2) * torch.exp(-ang_err / ang_std**2)
  return track * base_high_up(env, min_height, height_std, min_pitch_deg, asset_cfg)


def front_leg_pose(
  env: ManagerBasedRlEnv,
  pose_std: float,
  min_height: float,
  height_std: float,
  min_pitch_deg: float = 70.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Front-leg joints close to the default (folded) pose, gated by standing.

  asset_cfg.joint_names selects the front-leg joints.
  """
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  error = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
  pose_term = torch.exp(-torch.mean(torch.square(error), dim=1) / pose_std**2)
  robot_cfg = SceneEntityCfg(asset_cfg.name)
  return pose_term * base_high_up(env, min_height, height_std, min_pitch_deg, robot_cfg)


def is_biped_standing(
  env: ManagerBasedRlEnv,
  min_height: float,
  min_pitch_deg: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """1 when the base is high enough and pitched up enough (success metric)."""
  asset: Entity = env.scene[asset_cfg.name]
  up = -asset.data.projected_gravity_b[:, 0] >= math.sin(math.radians(min_pitch_deg))
  high = base_height(env, asset_cfg) >= min_height
  return (up & high).float()


def single_foot_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  threshold_min: float = 0.05,
  threshold_max: float = 0.5,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """1 while exactly one of the two hind feet is in the air for 0.05-0.5 s.

  Rewards alternating steps (not hopping with both feet, which mjlab's
  feet_air_time would also reward). Only active while a walking command is
  given (|v_xy| + |w_z| > command_threshold).
  """
  from mjlab.sensor import ContactSensor

  sensor: ContactSensor = env.scene[sensor_name]
  air = sensor.data.current_air_time
  assert air is not None
  in_air = air > 0.0
  one_up = in_air.sum(dim=1) == 1
  in_range = ((air > threshold_min) & (air < threshold_max)).any(dim=1)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  active = (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) > command_threshold
  return (one_up & in_range & active).float()
