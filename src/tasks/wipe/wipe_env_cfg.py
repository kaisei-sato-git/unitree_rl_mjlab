"""Front-left-foot pushing task, stage 1: stand on three legs (RAMBO-style).

The robot stands on FR, RL, RR and holds the FL foot at a commanded position
while a virtual external force (the opposite of the commanded pushing force)
acts on the FL foot. No wall in training (as in RAMBO); a wall is only added
for evaluation. Stage 1 has no walking (velocity command is not used).

Design: notes/mjlab/14_sponge_wipe.md in the inu_rl repository.
- Observations: proprioception (blind) + the foot command (target pos, force).
- Actions: joint position targets around the default four-leg pose.
- Rewards: foot position tracking, level base, base height, stand still,
  stance feet on the ground, FL foot off the ground, smoothness.
- Terminations: any non-foot geom touching the ground, large tilt, NaN.
"""

import math

import src.tasks.wipe.mdp as mdp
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

CMD = "foot"


def make_wipe_env_cfg() -> ManagerBasedRlEnvCfg:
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
      func=mdp.generated_commands, params={"command_name": CMD}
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

  # The critic also sees the true base velocity/height and the actual foot
  # position (training only).
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
    ),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": CMD}
    ),
    "base_height": ObservationTermCfg(func=mdp.base_height),
    "foot_pos": ObservationTermCfg(
      func=mdp.foot_pos_yaw, params={"command_name": CMD}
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
  # Actions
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
  # Commands (sampled once per episode, as in RAMBO)
  ##

  commands = {
    CMD: mdp.FootPosForceCommandCfg(
      resampling_time_range=(1.0e6, 1.0e6),
      debug_vis=True,
      ranges=mdp.FootPosForceCommandCfg.Ranges(),
    )
  }

  ##
  # Events
  ##

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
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
        "ranges": (0.5, 1.5),
        "shared_random": True,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "operation": "add",
        "ranges": {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.03, 0.03)},
      },
    ),
  }

  ##
  # Rewards
  ##

  rewards = {
    # Main task: FL foot at the target (coarse + fine), against the force.
    "track_foot": RewardTermCfg(
      func=mdp.track_foot_pos, weight=2.0, params={"command_name": CMD, "std": 0.1}
    ),
    "track_foot_fine": RewardTermCfg(
      func=mdp.track_foot_pos, weight=1.0, params={"command_name": CMD, "std": 0.03}
    ),
    # Body: level, at the normal height, not moving.
    "base_level": RewardTermCfg(func=mdp.base_level, weight=1.0, params={"std": 0.3}),
    "base_height": RewardTermCfg(
      func=mdp.base_height_track,
      weight=0.5,
      params={"target": 0.3, "std": 0.1},  # target set per robot.
    ),
    "base_still": RewardTermCfg(
      func=mdp.base_still, weight=1.0, params={"lin_std": 0.2, "ang_std": 0.3}
    ),
    # Contacts: the three stance feet down, the FL foot up.
    "stance_feet_missing": RewardTermCfg(
      func=mdp.stance_feet_missing,
      weight=-0.5,
      params={"sensor_name": "stance_feet_ground", "num_feet": 3},
    ),
    "fl_foot_ground": RewardTermCfg(
      func=mdp.contact_found, weight=-0.5, params={"sensor_name": "fl_foot_ground"}
    ),
    # Smoothness (protects the real robot).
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
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 10.0},
    ),
    "bad_orientation": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(50.0)}
    ),
    "nan_state": TerminationTermCfg(func=mdp.nan_detection),
  }

  ##
  # Metrics
  ##

  metrics = {
    "foot_err": MetricsTermCfg(
      func=mdp.foot_pos_error, reduce="mean", params={"command_name": CMD}
    ),
    "foot_within_5cm": MetricsTermCfg(
      func=mdp.foot_within, reduce="mean", params={"command_name": CMD, "threshold": 0.05}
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
      distance=1.5,
      elevation=-10.0,
      azimuth=120.0,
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
