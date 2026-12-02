"""Unitree GO2 front-left-foot pushing (sponge wiping) environment configuration."""

import mujoco

import src.tasks.wipe.mdp as mdp
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.assets.robots import get_go2_robot_cfg
from src.tasks.wipe.wipe_env_cfg import CMD, make_wipe_env_cfg

# Base height of the default four-leg pose (thigh 0.9, calf -1.8).
GO2_STAND_HEIGHT = 0.30


def unitree_go2_wipe_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 1: stand on FR/RL/RR, hold the FL foot at a target against a force."""
  cfg = make_wipe_env_cfg()

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}
  cfg.viewer.body_name = "base_link"

  foot_geoms = tuple(f"{n}_foot_collision" for n in ("FR", "FL", "RR", "RL"))
  stance_geoms = tuple(f"{n}_foot_collision" for n in ("FR", "RR", "RL"))
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_geoms
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["base_height"].params["target"] = GO2_STAND_HEIGHT

  def feet_sensor(name: str, geoms) -> ContactSensorCfg:
    return ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode="geom", pattern=geoms, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_sensor("stance_feet_ground", stance_geoms),
    feet_sensor("fl_foot_ground", ("FL_foot_collision",)),
    # Terminate: any non-foot collision geom on the ground.
    ContactSensorCfg(
      name="nonfoot_ground_touch",
      primary=ContactMatch(
        mode="geom", entity="robot", pattern=r".*_collision\d*$", exclude=foot_geoms
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  if play:
    cfg.episode_length_s = 20.0
    cfg.observations["actor"].enable_corruption = False
    cfg.commands[CMD].force_curriculum_steps = 0  # full force range
  else:
    cfg.commands[CMD].debug_vis = False

  return cfg


##
# Wall test (viewing / evaluation only; same policy as Wipe-Stand)
##

WALL_HALF = (0.02, 0.6, 0.4)


def get_wall_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="wall")
  body.add_geom(
    name="wall_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=WALL_HALF,
    friction=(0.8, 0.005, 0.0001),
    rgba=(0.6, 0.7, 0.9, 0.5),
  )
  return spec


def unitree_go2_wipe_wall_test_env_cfg(
  play: bool = False, wipe: bool = False
) -> ManagerBasedRlEnvCfg:
  """A wall 0.4 m in front; push it with 0/10/20/30 N (env index % 4).

  The virtual force is off: the policy only observes the commanded force."""
  cfg = unitree_go2_wipe_stand_env_cfg(play=True)
  cfg.scene.num_envs = 4
  cfg.scene.entities["wall"] = EntityCfg(spec_fn=get_wall_spec)
  rb = cfg.events["reset_base"].params["pose_range"]
  rb["x"] = (0.0, 0.0)
  rb["y"] = (0.0, 0.0)
  rb["yaw"] = (0.0, 0.0)
  cfg.commands[CMD] = mdp.WallTestCommandCfg(
    resampling_time_range=(1.0e6, 1.0e6),
    debug_vis=True,
    ranges=mdp.FootPosForceCommandCfg.Ranges(),
    wall_half=WALL_HALF,
    wipe=wipe,
  )
  cfg.viewer.azimuth = 60.0
  return cfg
