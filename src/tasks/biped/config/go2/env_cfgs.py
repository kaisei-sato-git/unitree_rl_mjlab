"""Unitree GO2 hind-leg biped environment configuration."""

from dataclasses import replace

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.assets.robots import get_go2_robot_cfg
from src.tasks.biped.biped_env_cfg import make_biped_env_cfg

# Biped default pose (also the action offset). Found by inverse dynamics
# (notes/mjlab/07_biped.md): with the base pitched 80 deg nose-up, the whole-body
# CoM is right above the hind feet (offset -0.001 m) and static torques are
# hind thigh 3.5/23.5 Nm, hind calf 12.6/45 Nm. Front legs fold in front of the
# chest (thigh 0 = pointing along the belly, calf folded).
GO2_BIPED_JOINT_POS = {
  ".*_hip_joint": 0.0,
  "F[LR]_thigh_joint": 0.0,
  "F[LR]_calf_joint": -2.5,
  "R[LR]_thigh_joint": 2.05,
  "R[LR]_calf_joint": -1.6,
}
# Base height above the ground in that pose (0.506 m at 80 deg, 0.50 at 70-90).
GO2_BIPED_BASE_HEIGHT = 0.51
# Height reward is full above this (allows a crouch down to ~0.45 m).
GO2_BIPED_MIN_HEIGHT = 0.45
# "Standing" for the success metric.
GO2_SUCCESS_MIN_HEIGHT = 0.40


def get_go2_biped_robot_cfg() -> EntityCfg:
  cfg = get_go2_robot_cfg()
  # The root orientation stays level here; the reset event pitches it nose-up.
  cfg.init_state = replace(
    cfg.init_state,
    pos=(0.0, 0.0, GO2_BIPED_BASE_HEIGHT),
    joint_pos=dict(GO2_BIPED_JOINT_POS),
  )
  return cfg


def unitree_go2_biped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree GO2 hind-leg biped configuration (stage 1: stand in place)."""
  cfg = make_biped_env_cfg()

  cfg.scene.entities = {"robot": get_go2_biped_robot_cfg()}
  cfg.viewer.body_name = "base_link"

  foot_geoms = tuple(f"{n}_foot_collision" for n in ("FR", "FL", "RR", "RL"))
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_geoms
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  # Ground contact sensors (history over the 4 physics substeps).
  def ground_touch(name: str, pattern: str) -> ContactSensorCfg:
    return ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode="geom", entity="robot", pattern=pattern),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    # Terminate: base, any front-leg geom (incl. front feet), hind hips.
    ground_touch(
      "fall_ground_touch",
      r"^(base\d_collision|F[LR]_.*_collision\d*|R[LR]_hip_collision)$",
    ),
    # Penalty: hind thigh / shin.
    ground_touch("leg_ground_touch", r"^R[LR]_(thigh|calf\d)_collision$"),
  )

  for name in ("base_high", "track_velocity", "front_leg_pose"):
    cfg.rewards[name].params["min_height"] = GO2_BIPED_MIN_HEIGHT
  cfg.rewards["front_leg_pose"].params["asset_cfg"].joint_names = (
    "F[LR]_.*_joint",
  )
  for name in ("success", "standing_time"):
    cfg.metrics[name].params["min_height"] = GO2_SUCCESS_MIN_HEIGHT

  if play:
    cfg.episode_length_s = 20.0
    cfg.observations["actor"].enable_corruption = False

  return cfg
