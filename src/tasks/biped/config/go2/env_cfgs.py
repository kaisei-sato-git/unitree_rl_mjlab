"""Unitree GO2 hind-leg biped environment configuration."""

from dataclasses import replace

import mujoco

import src.tasks.biped.mdp as mdp
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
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
    # The viser joystick needs a non-zero max (its slider min is 0.1). The
    # command stays zero: rel_standing_envs = 1.0 and the joystick is off.
    twist = cfg.commands["twist"]
    twist.ranges = replace(
      twist.ranges, lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1)
    )

  return cfg


##
# Stage 3a: stand on the hind legs and hold a box on the front legs.
##

# Front legs as a tray: thighs forward and tilted up 0.3 rad (towards the
# chest), shins raised as a lip (calf -1.15 keeps 0.22 rad from the soft
# joint limit -0.93). The box rests on both front thighs between
# the head and the shins (checked by forward kinematics: no penetration).
GO2_CARRY_FRONT_POS = {"F[LR]_thigh_joint": -0.3, "F[LR]_calf_joint": -1.15}
# Box half sizes in the base frame (x = up when standing, y = lateral,
# z = backward; the belly faces -z): 10 cm tall, 32 cm wide, 7 cm deep.
GO2_BOX_HALF_SIZE = (0.05, 0.16, 0.035)
# Box center in the base frame at reset (on top of the front thighs).
GO2_BOX_OFFSET = (0.323, 0.0, -0.1435)
# The box counts as dropped (terminate) beyond this distance from the offset.
GO2_BOX_MAX_ERROR = 0.15


def get_box_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box_joint")
  body.add_geom(
    name="box_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=GO2_BOX_HALF_SIZE,
    mass=1.0,  # Randomized per episode by the box_mass event.
    friction=(0.8, 0.005, 0.0001),
    condim=3,
    rgba=(0.8, 0.55, 0.25, 1.0),
  )
  return spec


def unitree_go2_biped_carry_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stand on the hind legs while holding a box (0.1-2 kg) on the front legs."""
  cfg = unitree_go2_biped_env_cfg(play=play)

  robot = cfg.scene.entities["robot"]
  robot.init_state = replace(
    robot.init_state,
    joint_pos={**robot.init_state.joint_pos, **GO2_CARRY_FRONT_POS},
  )
  cfg.scene.entities["box"] = EntityCfg(spec_fn=get_box_spec)
  cfg.sim.njmax = 400

  # Reset the robot and put the box on the front thighs.
  pose_range = cfg.events["reset_base"].params["pose_range"]
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_robot_and_box,
    mode="reset",
    params={"pose_range": pose_range, "box_offset": GO2_BOX_OFFSET},
  )
  # No joint noise on the front legs (the shins would push into the box), but
  # they must still be reset to the default pose every episode.
  cfg.events["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=("R[LR]_.*_joint",)
  )
  cfg.events["reset_front_joints"] = EventTermCfg(
    func=mdp.reset_joints_by_offset,
    mode="reset",
    params={
      "position_range": (0.0, 0.0),
      "velocity_range": (0.0, 0.0),
      "asset_cfg": SceneEntityCfg("robot", joint_names=("F[LR]_.*_joint",)),
    },
  )
  cfg.events["box_mass"] = EventTermCfg(
    func=mdp.box_mass_uniform,
    mode="reset",
    params={"mass_range": (0.1, 2.0), "asset_cfg": SceneEntityCfg("box")},
  )

  stand = {
    "min_height": GO2_BIPED_MIN_HEIGHT,
    "height_std": 0.1,
    "min_pitch_deg": cfg.rewards["body_up"].params["min_pitch_deg"],
  }
  cfg.rewards["box_held"] = RewardTermCfg(
    func=mdp.box_held,
    weight=1.0,
    params={"box_offset": GO2_BOX_OFFSET, "std": 0.05, **stand},
  )
  cfg.terminations["box_dropped"] = TerminationTermCfg(
    func=mdp.box_dropped,
    params={"box_offset": GO2_BOX_OFFSET, "max_error": GO2_BOX_MAX_ERROR},
  )
  for name, reduce in (("success", "last"), ("standing_time", "mean")):
    cfg.metrics[name] = MetricsTermCfg(
      func=mdp.is_standing_with_box,
      reduce=reduce,
      params={
        "min_height": GO2_SUCCESS_MIN_HEIGHT,
        "min_pitch_deg": stand["min_pitch_deg"],
        "box_offset": GO2_BOX_OFFSET,
        "max_error": GO2_BOX_MAX_ERROR,
      },
    )
  return cfg


##
# Stage 3b: varied loads (box / lying cylinder / sphere) dropped onto the
# front legs. Sizes chosen so the load rests on the front-leg tray (checked by
# dropping loads on a frozen robot, notes/mjlab/07_biped.md):
# - thighs are 25.9 cm apart (inner edges) -> boxes/cylinders 28-40 cm wide,
#   spheres 27-30 cm in diameter (smaller spheres fall between the thighs);
# - head and shins leave ~7 cm of depth -> boxes 5-7 cm deep, cylinders
#   5-8 cm in diameter; spheres rest on the head and the front feet.
##

GO2_LOAD_RANGES = {
  "box_half_x": (0.025, 0.075),  # height 5-15 cm
  "box_half_y": (0.14, 0.20),  # width 28-40 cm
  "box_half_z": (0.025, 0.035),  # depth 5-7 cm
  "cyl_radius": (0.025, 0.04),  # diameter 5-8 cm
  "cyl_half_len": (0.14, 0.20),  # length 28-40 cm
  "sph_radius": (0.135, 0.15),  # diameter 27-30 cm
}
# Measured resting positions (base frame); sphere: (x0, z0, r0, slope).
GO2_LOAD_REST = {
  "box": (0.257, -0.1435),
  "cyl": (0.258, -0.14),
  "sph": (0.435, -0.174, 0.135, 2.73),
}
GO2_LOAD_MAX_ERROR = 0.20
# Below this base-frame x the load has fallen below the front thighs.
GO2_LOAD_MIN_BASE_X = 0.15


def get_load_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box_joint")
  common = {"friction": (0.8, 0.005, 0.0001), "condim": 3, "mass": 0.3}
  body.add_geom(
    name="load_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.05, 0.16, 0.03),
    rgba=(0.8, 0.55, 0.25, 1.0), **common,
  )
  body.add_geom(  # Axis (local z) rotated onto the body y axis.
    name="load_cyl", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.03, 0.16, 0.0),
    quat=(0.7071068, 0.7071068, 0.0, 0.0), rgba=(0.25, 0.55, 0.8, 1.0), **common,
  )
  body.add_geom(
    name="load_sph", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.14, 0.0, 0.0),
    rgba=(0.85, 0.3, 0.3, 1.0), **common,
  )
  return spec


def unitree_go2_biped_carry_var_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Varied loads (shape, size, 0.1-2 kg) dropped from 1-5 cm onto the front legs."""
  cfg = unitree_go2_biped_carry_env_cfg(play=play)
  cfg.scene.entities["box"] = EntityCfg(spec_fn=get_load_spec)

  pose_range = cfg.events["reset_base"].params["pose_range"]
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_robot_and_load,
    mode="reset",
    params={
      "pose_range": pose_range,
      "shape_probs": (1.0, 1.0, 1.0),
      **GO2_LOAD_RANGES,
      "rest": GO2_LOAD_REST,
      "drop_height": (0.01, 0.05),
      "extra_drop_sph": 0.01,
      "jitter_y": 0.02,
      "jitter_z": 0.005,
      "max_rot_deg": 5.0,
      "mass_range": (0.1, 2.0),
    },
  )
  del cfg.events["box_mass"]  # Mass is set together with the shape.

  stand = {k: v for k, v in cfg.rewards["box_held"].params.items() if k in ("min_height", "height_std", "min_pitch_deg")}
  del cfg.rewards["box_held"]
  cfg.rewards["load_held"] = RewardTermCfg(
    func=mdp.load_held, weight=1.0, params={"std": 0.05, **stand}
  )
  del cfg.terminations["box_dropped"]
  drop = {"max_error": GO2_LOAD_MAX_ERROR, "min_base_x": GO2_LOAD_MIN_BASE_X}
  cfg.terminations["load_dropped"] = TerminationTermCfg(func=mdp.load_dropped, params=drop)
  for name, reduce in (("success", "last"), ("standing_time", "mean")):
    cfg.metrics[name] = MetricsTermCfg(
      func=mdp.is_standing_with_load,
      reduce=reduce,
      params={
        "min_height": GO2_SUCCESS_MIN_HEIGHT,
        "min_pitch_deg": stand["min_pitch_deg"],
        **drop,
      },
    )
  return cfg


##
# Stage 3c: a large soft cushion (flattened ellipsoid, ~20 x 35 x 30 cm:
# half of the Go2 height, about the Go2 width) dropped from ~10 cm.
# Front legs: thighs forward (0.3), shins raised (-1.2); the cushion rests on
# the thighs/shins and leans on the head (frozen-robot drop tests in
# notes/mjlab/09_biped_cushion.md). A V-shaped hug in front of the belly does
# not fit a 30 cm thick cushion (its top hits the head).
##

GO2_CUSHION_FRONT_POS = {"F[LR]_thigh_joint": 0.3, "F[LR]_calf_joint": -1.2}
GO2_CUSHION_SEMI = (0.10, 0.175, 0.15)  # base frame: x up, y lateral, z back
GO2_CUSHION_REF = (0.30, 0.0, -0.225)  # typical resting center (base frame)
# Start: first touch is at x ~0.39 (z -0.21) -> 10 cm above.
GO2_CUSHION_START = (0.49, 0.0, -0.21)
GO2_CUSHION_MAX_ERROR = 0.25
GO2_CUSHION_MIN_BASE_X = 0.10


def get_cushion_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box_joint")
  body.add_geom(
    name="cushion",
    type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    size=GO2_CUSHION_SEMI,
    mass=1.0,
    friction=(0.8, 0.005, 0.0001),
    condim=3,
    # Soft contact (sinks in a little, little bounce). priority 2 > robot
    # geoms (0, feet 1) so these parameters are used for robot-cushion contacts.
    priority=2,
    solref=(0.05, 1.0),
    solimp=(0.6, 0.95, 0.03, 0.5, 2.0),
    rgba=(0.95, 0.85, 0.7, 1.0),
  )
  return spec


def unitree_go2_biped_cushion_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stand on the hind legs and hold a soft cushion dropped from ~10 cm."""
  cfg = unitree_go2_biped_carry_var_env_cfg(play=play)
  robot = cfg.scene.entities["robot"]
  robot.init_state = replace(
    robot.init_state,
    joint_pos={**robot.init_state.joint_pos, **GO2_CUSHION_FRONT_POS},
  )
  cfg.scene.entities["box"] = EntityCfg(spec_fn=get_cushion_spec)

  pose_range = cfg.events["reset_base"].params["pose_range"]
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_robot_and_cushion,
    mode="reset",
    params={
      "pose_range": pose_range,
      "semi_axes": GO2_CUSHION_SEMI,
      "size_scale": (0.9, 1.1),
      "ref": GO2_CUSHION_REF,
      "start": GO2_CUSHION_START,
      "jitter": (0.0, 0.02, 0.01),
      "max_rot_deg": 5.0,
      "mass_range": (0.1, 2.0),
    },
  )
  cfg.rewards["load_held"].params["std"] = 0.08
  drop = {"max_error": GO2_CUSHION_MAX_ERROR, "min_base_x": GO2_CUSHION_MIN_BASE_X}
  cfg.terminations["load_dropped"].params.update(drop)
  for name in ("success", "standing_time"):
    cfg.metrics[name].params.update(drop)
  return cfg


def unitree_go2_biped_cushion_robust_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Hold the cushion in place, robust to pushes and gentle on the hind thighs.

  For the real robot (walking with the cushion was dropped, notes 10/11):
  - Random horizontal pushes up to 0.5 m/s every 4-7 s (20 s episodes).
  - Extra torque penalty on the hind thigh joints (the hip-pitch joints that
    carry the body weight; about 33% of the 23.5 Nm limit while standing).
  """
  cfg = unitree_go2_biped_cushion_env_cfg(play=play)
  cfg.episode_length_s = 20.0
  cfg.events["push_robot"] = EventTermCfg(
    func=mdp.push_by_setting_velocity,
    mode="interval",
    interval_range_s=(4.0, 7.0),
    params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
  )
  cfg.rewards["hind_thigh_torque"] = RewardTermCfg(
    func=mdp.joint_torques_l2,
    weight=-2e-3,
    params={
      "asset_cfg": SceneEntityCfg("robot", actuator_names=(r"R[LR]_thigh_joint",))
    },
  )
  return cfg


##
# Stage 4: walk while holding the cushion (catch first, then walk).
##


def unitree_go2_biped_cushion_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Catch the cushion (zero command for 1.5-3 s), then follow walking commands.

  Commands (forward = belly direction): forward -0.2..0.3 m/s, yaw +-0.5 rad/s,
  no lateral; resampled every 3-6 s, 20% of them zero. Adds an alternating
  step reward (one hind foot in the air for 0.05-0.5 s) and a foot-slip
  penalty, both only while walking is commanded.
  """
  cfg = unitree_go2_biped_cushion_env_cfg(play=play)
  cfg.episode_length_s = 20.0

  cfg.commands["twist"] = mdp.HoldThenVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 6.0),
    rel_standing_envs=0.2,
    heading_command=False,
    debug_vis=False,
    hold_time_range=(1.5, 3.0),
    ranges=mdp.HoldThenVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.2, 0.3),
      lin_vel_y=(0.0, 0.0),
      ang_vel_z=(-0.5, 0.5),
    ),
  )
  if play:
    # The viser joystick needs a non-zero max for every axis.
    cmd = cfg.commands["twist"]
    cmd.ranges = replace(cmd.ranges, lin_vel_y=(-0.1, 0.1))
    cmd.rel_standing_envs = 0.0

  hind_feet = ContactSensorCfg(
    name="hind_feet_contact",
    primary=ContactMatch(
      mode="geom", entity="robot", pattern=r"^R[LR]_foot_collision$"
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (hind_feet,)

  track = cfg.rewards["track_velocity"]
  track.weight = 2.0
  track.params["lin_std"] = 0.2
  cfg.rewards["single_foot_air_time"] = RewardTermCfg(
    func=mdp.single_foot_air_time,
    weight=0.5,
    params={"sensor_name": "hind_feet_contact", "command_name": "twist"},
  )
  cfg.rewards["foot_slip"] = RewardTermCfg(
    func=mdp.feet_slip,
    weight=-0.25,
    params={
      "sensor_name": "hind_feet_contact",
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=("RL", "RR")),
    },
  )
  return cfg
