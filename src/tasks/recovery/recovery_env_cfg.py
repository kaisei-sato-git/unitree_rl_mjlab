"""Fall recovery (get-up) task configuration.

Each episode starts with the robot dropped from the air with a random
orientation (on its side, back, upside down, ...) and random joint angles.
The policy has to right itself and stand up in the default pose.

There is no command: the policy observes only proprioception
(base angular velocity, gravity direction, joint state, last action).
"""

import math

import src.tasks.recovery.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.envs.mdp import dr
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig


def make_recovery_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create base fall recovery task configuration (flat ground)."""

  ##
  # Observations (same as velocity tracking minus command and gait phase)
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
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      # Larger than walking (0.25): getting up needs large joint motions.
      scale=0.5,
      use_default_offset=True,
    )
  }

  ##
  # Events
  ##

  events = {
    # Drop from 0.1-0.3 m above the default height with any orientation.
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.1, 0.3),
          "roll": (-math.pi, math.pi),
          "pitch": (-math.pi / 2, math.pi / 2),
          "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {},
      },
    ),
    # Random joint angles (clamped to the soft joint limits).
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-1.0, 1.0),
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
          0: (-0.05, 0.05),
          1: (-0.05, 0.05),
          2: (-0.05, 0.05),
        },
      },
    ),
  }

  ##
  # Rewards
  ##

  rewards = {
    # Stage 1: right the base.
    "upright": RewardTermCfg(func=mdp.upright, weight=1.0),
    # Stage 2: raise the base (only while upright).
    "base_height": RewardTermCfg(
      func=mdp.base_height_upright,
      weight=1.0,
      params={"target_height": 0.0, "std": 0.1},  # Set per-robot.
    ),
    # Stage 3: settle into the default standing pose (only while standing).
    "standing_pose": RewardTermCfg(
      func=mdp.standing_pose,
      weight=1.0,
      params={"target_height": 0.0, "height_std": 0.1, "pose_std": 0.3},
    ),
    # Keep the motion gentle (protects the real robot).
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_vel_l2": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-3),
    "joint_torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-1e-4),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
  }

  ##
  # Terminations (only time out: starting fallen is the point of this task)
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }

  ##
  # Metrics
  ##

  metrics = {
    # Fraction of episodes that end standing (logged as Episode_Metrics/success).
    "success": MetricsTermCfg(
      func=mdp.is_standing,
      reduce="last",
      params={"min_height": 0.0, "max_tilt_cos": math.cos(math.radians(20.0))},
    ),
    # Fraction of time spent standing during the episode.
    "standing_time": MetricsTermCfg(
      func=mdp.is_standing,
      reduce="mean",
      params={"min_height": 0.0, "max_tilt_cos": math.cos(math.radians(20.0))},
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
    commands={},
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum={},
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=1.5,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      njmax=300,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
      ),
    ),
    decimation=4,
    # ~1 s to fall and land, then time to get up and hold the pose.
    episode_length_s=6.0,
  )
