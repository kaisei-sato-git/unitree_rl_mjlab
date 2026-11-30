"""Hind-leg bipedal task configuration (stage 1: stand in place).

Each episode starts with the robot already standing on its hind legs (base
pitched nose-up by 75-85 deg, joints near the biped default pose). The policy
has to keep balancing on the two hind feet without touching the ground with
the base or the front legs.

Design (see notes/mjlab/07_biped.md in the inu_rl repository):
- Observations: proprioception only (blind), plus the velocity command.
  The command is fixed at zero in stage 1 and kept in the observation so that
  stage 2 (walking) can resume from a stage-1 checkpoint.
- Actions: joint position targets around a biped default pose (set per robot).
- Rewards: staged (body up -> base high -> stand still / front-leg pose).
- Terminations: base, front-leg or hind-hip contact with the ground.
"""

import math

import src.tasks.biped.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig
from src.tasks.velocity.mdp import UniformVelocityCommandCfg

# Base pitched up by at least this much counts as "body up" (full reward).
MIN_PITCH_DEG = 70.0


def make_biped_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create base hind-leg biped configuration (flat ground, stand in place)."""

  ##
  # Observations
  ##

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      params={"biased": True},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  # The critic also sees the true base velocity and height (training only).
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
    ),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "base_height": ObservationTermCfg(
      func=mdp.base_height,
      params={"asset_cfg": SceneEntityCfg("robot")},
    ),
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=1,
      # A diverged physics state must not stop the whole run (stairs lesson).
      nan_policy="warn",
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
      nan_policy="warn",
    ),
  }

  ##
  # Actions (around the biped default pose; see the robot config)
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.25,
      use_default_offset=True,
    )
  }

  ##
  # Commands (forward/left in the belly direction, yaw rate; zero in stage 1)
  ##

  commands = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(5.0, 10.0),
      rel_standing_envs=1.0,
      heading_command=False,
      debug_vis=False,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(0.0, 0.0),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
      ),
    )
  }

  ##
  # Events
  ##

  events = {
    # The default root orientation is level; the reset rotates it nose-up.
    # quat_from_euler_xyz applies roll, then pitch, then world yaw, so the yaw
    # here is a heading around the world z axis. Negative pitch = nose up.
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.0, 0.02),
          "roll": (-math.radians(5.0), math.radians(5.0)),
          "pitch": (-math.radians(85.0), -math.radians(75.0)),
          "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.1, 0.1),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per-robot.
        "operation": "abs",
        "ranges": (0.3, 1.6),
        "shared_random": True,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.015, 0.015),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "operation": "add",
        "ranges": {
          0: (-0.03, 0.03),
          1: (-0.03, 0.03),
          2: (-0.03, 0.03),
        },
      },
    ),
  }

  ##
  # Rewards
  ##

  stand = {"min_height": 0.0, "height_std": 0.1}  # min_height set per robot.
  rewards = {
    # Stage 1: pitch the base up (x axis to the sky).
    "body_up": RewardTermCfg(
      func=mdp.body_up, weight=1.0, params={"min_pitch_deg": MIN_PITCH_DEG}
    ),
    # Stage 2: keep the base high (only while the body is up).
    "base_high": RewardTermCfg(
      func=mdp.base_high_up,
      weight=1.0,
      params={"min_height": 0.0, "std": 0.1, "min_pitch_deg": MIN_PITCH_DEG},
    ),
    # Stage 3 (only while standing): follow the command (zero = stand still)...
    "track_velocity": RewardTermCfg(
      func=mdp.track_biped_velocity,
      weight=1.0,
      params={
        "command_name": "twist",
        "lin_std": 0.25,
        "ang_std": 0.5,
        "min_pitch_deg": MIN_PITCH_DEG,
        **stand,
      },
    ),
    # ...and keep the front legs near the folded pose (weak).
    "front_leg_pose": RewardTermCfg(
      func=mdp.front_leg_pose,
      weight=0.5,
      params={
        "pose_std": 0.5,
        "min_pitch_deg": MIN_PITCH_DEG,
        "asset_cfg": SceneEntityCfg("robot", joint_names=()),  # Set per-robot.
        **stand,
      },
    ),
    # Hind thigh/calf touching the ground (e.g. sitting on the shins).
    "leg_contact": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": "leg_ground_touch", "force_threshold": 10.0},
    ),
    # Keep the motion gentle (protects the real robot).
    # World-frame roll/pitch rate of the base (wobbling).
    "base_ang_vel_xy": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty, weight=-0.02
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_vel_l2": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-3),
    "joint_torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-2e-4),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
  }

  ##
  # Terminations
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    # Base, front legs or hind hips touching the ground = fell (sensor per robot).
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": "fall_ground_touch", "force_threshold": 10.0},
    ),
    "nan_state": TerminationTermCfg(func=mdp.nan_detection),
  }

  ##
  # Metrics
  ##

  metrics = {
    # Fraction of episodes that end standing (Episode_Metrics/success).
    "success": MetricsTermCfg(
      func=mdp.is_biped_standing,
      reduce="last",
      params={"min_height": 0.0, "min_pitch_deg": MIN_PITCH_DEG},
    ),
    # Fraction of time spent standing during the episode.
    "standing_time": MetricsTermCfg(
      func=mdp.is_biped_standing,
      reduce="mean",
      params={"min_height": 0.0, "min_pitch_deg": MIN_PITCH_DEG},
    ),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum={},
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=2.0,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      njmax=300,
      contact_sensor_maxmatch=64,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
      ),
    ),
    decimation=4,
    episode_length_s=10.0,
  )
