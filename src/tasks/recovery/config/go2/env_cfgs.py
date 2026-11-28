"""Unitree GO2 fall recovery environment configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg
from src.assets.robots import get_go2_robot_cfg
from src.tasks.recovery.recovery_env_cfg import make_recovery_env_cfg

# Base height when standing in the default pose. Forward kinematics with
# hip +-0.1, thigh 0.9, calf -1.8 and foot sphere radius 0.022 gives 0.295 m;
# slightly lower to allow for the PD sag under the robot's weight.
GO2_STAND_HEIGHT = 0.29
# "Standing" for the success metric: base above this height and tilt < 20 deg.
GO2_SUCCESS_MIN_HEIGHT = 0.25


def unitree_go2_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree GO2 fall recovery configuration (flat ground)."""
  cfg = make_recovery_env_cfg()

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}
  cfg.viewer.body_name = "base_link"

  foot_names = ("FR", "FL", "RR", "RL")
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["base_height"].params["target_height"] = GO2_STAND_HEIGHT
  cfg.rewards["standing_pose"].params["target_height"] = GO2_STAND_HEIGHT
  for name in ("success", "standing_time"):
    cfg.metrics[name].params["min_height"] = GO2_SUCCESS_MIN_HEIGHT

  if play:
    # Longer episodes to watch the robot stand after getting up.
    cfg.episode_length_s = 10.0
    cfg.observations["actor"].enable_corruption = False

  return cfg
