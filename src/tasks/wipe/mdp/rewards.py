"""Rewards and observations for the FL-foot pushing (sponge wiping) task.

Tracking terms follow RAMBO (exp(-err^2 / std^2)), but are summed with weights
like our earlier tasks instead of multiplied (see notes/mjlab/14_sponge_wipe.md).
"""

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

_ROBOT = SceneEntityCfg("robot")


def track_foot_pos(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
  """FL foot near the commanded position."""
  term = env.command_manager.get_term(command_name)
  err = term.foot_pos_error()
  return torch.exp(-torch.square(err) / std**2)


def base_level(env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Base kept level (projected gravity close to (0, 0, -1))."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  target = torch.zeros_like(g)
  target[:, 2] = -1.0
  err = torch.norm(g - target, dim=1)
  return torch.exp(-torch.square(err) / std**2)


def base_height_track(
  env: ManagerBasedRlEnv, target: float, std: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  err = asset.data.root_link_pos_w[:, 2] - target
  return torch.exp(-torch.square(err) / std**2)


def base_still(
  env: ManagerBasedRlEnv, lin_std: float, ang_std: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Stand in place: base planar velocity and yaw rate near zero."""
  asset: Entity = env.scene[asset_cfg.name]
  lin = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
  ang = torch.abs(asset.data.root_link_ang_vel_b[:, 2])
  return torch.exp(-torch.square(lin) / lin_std**2) * torch.exp(-torch.square(ang) / ang_std**2)


def contact_found(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Number of geoms of the sensor touching the ground (0..N)."""
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  assert found is not None
  return (found > 0).float().reshape(env.num_envs, -1).sum(dim=1)


def stance_feet_missing(env: ManagerBasedRlEnv, sensor_name: str, num_feet: int) -> torch.Tensor:
  """Number of stance feet (FR, RL, RR) NOT touching the ground."""
  return num_feet - contact_found(env, sensor_name)


##
# Observations / metrics
##


def base_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2:3]


def foot_pos_yaw(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Actual FL foot position in the yaw frame (critic only)."""
  return env.command_manager.get_term(command_name).foot_pos_yaw()


def foot_pos_error(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return env.command_manager.get_term(command_name).foot_pos_error()


def foot_within(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
  return (foot_pos_error(env, command_name) < threshold).float()
