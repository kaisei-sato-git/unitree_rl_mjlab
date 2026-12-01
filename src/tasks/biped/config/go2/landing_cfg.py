"""Landing task (Unitree-GO2-Biped-Landing).

From a tipping hind-leg stance holding the cushion, put the front legs down
gently and stand on four legs. Built on the Recovery task (same observations
and actions around the quadruped default pose, same "stand on four legs"
rewards), so it can start from the Recovery checkpoint. The cushion is
simulated because it changes how the robot tips over and it lands right where
the front feet go (notes/mjlab/11_biped_cushion_safe.md).
"""

from dataclasses import replace

import src.tasks.biped.mdp as mdp
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.tasks.recovery.config.go2.env_cfgs import unitree_go2_recovery_env_cfg
from src.tasks.recovery.config.go2.rl_cfg import unitree_go2_recovery_ppo_runner_cfg

from .env_cfgs import (
  GO2_BIPED_BASE_HEIGHT,
  GO2_BIPED_JOINT_POS,
  GO2_CUSHION_FRONT_POS,
  GO2_CUSHION_REF,
  GO2_CUSHION_SEMI,
  get_cushion_spec,
)

# Hind feet sit this high above the ground at reset (foot sphere radius 0.022).
GO2_FOOT_CLEARANCE = 0.025
# Front foot force above this is penalized [N] (standing: ~40 N per front foot).
GO2_FRONT_IMPACT_THRESHOLD = 100.0


def _ground_touch(name: str, pattern: str) -> ContactSensorCfg:
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(mode="geom", entity="robot", pattern=pattern),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )


def unitree_go2_biped_landing_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_recovery_env_cfg(play=play)
  robot = cfg.scene.entities["robot"]
  # Default joint pose stays the quadruped stance (observations/actions).
  robot.init_state = replace(robot.init_state, pos=(0.0, 0.0, GO2_BIPED_BASE_HEIGHT))
  cfg.scene.entities["box"] = EntityCfg(spec_fn=get_cushion_spec)

  cfg.events.pop("reset_robot_joints")
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_landing,
    mode="reset",
    params={
      "joint_pos": {**GO2_BIPED_JOINT_POS, **GO2_CUSHION_FRONT_POS},
      "joint_noise": 0.15,
      "pitch_deg": (45.0, 95.0),  # 90 = base vertical; standing is ~80-83
      "roll_deg": 15.0,
      "lin_vel_xy": 0.5,
      # Base frame: y > 0 tips forward onto the front legs.
      "ang_vel_b": {"x": (-0.8, 0.8), "y": (-0.5, 2.0), "z": (-0.8, 0.8)},
      "foot_clearance": GO2_FOOT_CLEARANCE,
      "hind_foot_geoms": ("RL_foot_collision", "RR_foot_collision"),
      "cushion": {
        "semi_axes": GO2_CUSHION_SEMI,
        "size_scale": (0.9, 1.1),
        "ref": GO2_CUSHION_REF,
        "start": (GO2_CUSHION_REF[0] + 0.01, GO2_CUSHION_REF[1], GO2_CUSHION_REF[2]),
        "jitter": (0.0, 0.01, 0.01),
        "max_rot_deg": 5.0,
        "mass_range": (0.1, 2.0),
      },
    },
  )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    _ground_touch("front_feet_touch", r"^F[LR]_foot_collision$"),
    # Anything but the feet hitting the ground (base/head, legs, hips).
    _ground_touch(
      "body_touch",
      r"^(base\d_collision|[FR][LR]_hip_collision|[FR][LR]_thigh_collision|[FR][LR]_calf\d_collision)$",
    ),
  )
  cfg.sim.contact_sensor_maxmatch = 64

  # A rare physics blow-up (seen at iteration 2000 of the first run) must end
  # only that episode, not the whole run (same as the biped tasks).
  for group in ("actor", "critic"):
    cfg.observations[group].nan_policy = "warn"
  cfg.terminations["nan_state"] = TerminationTermCfg(func=mdp.nan_detection)

  # Gentleness: no slamming, no hitting the body, slower joints.
  cfg.rewards["front_impact"] = RewardTermCfg(
    func=mdp.contact_force_excess,
    weight=-0.01,
    params={"sensor_name": "front_feet_touch", "threshold": GO2_FRONT_IMPACT_THRESHOLD},
  )
  cfg.rewards["body_contact"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": "body_touch", "force_threshold": 10.0},
  )
  cfg.rewards["joint_vel_l2"].weight = -3e-3
  cfg.rewards["joint_torques_l2"].weight = -3e-4
  return cfg


def unitree_go2_biped_landing_wide_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Landing v2 (Unitree-GO2-Biped-Landing-Wide): also sideways/backward falls,
  and 30% of the episodes start already fallen (get up calmly).

  - Tipping starts (70%): stance angle 45-120 deg (was 45-95), roll +-40 deg
    (was 15), faster sideways/backward tipping, lin vel +-0.7 m/s.
  - Fallen starts (30%): any orientation, random joints, cushion dropped nearby.
  - Calmer: action rate penalty x3 (-0.01 -> -0.03). Episodes 8 s (was 6 s).
  """
  cfg = unitree_go2_biped_landing_env_cfg(play=play)
  p = cfg.events["reset_base"].params
  p["pitch_deg"] = (45.0, 120.0)
  p["roll_deg"] = 40.0
  p["lin_vel_xy"] = 0.7
  p["ang_vel_b"] = {"x": (-2.0, 2.0), "y": (-1.5, 2.0), "z": (-1.0, 1.0)}
  p["fallen_prob"] = 0.3
  cfg.rewards["action_rate_l2"].weight = -0.03
  cfg.episode_length_s = 10.0 if play else 8.0
  return cfg


def unitree_go2_biped_landing_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Recovery settings (log dir go2_recovery, so it can resume from it) with
  the lower entropy bonus used for the cushion tasks."""
  cfg = unitree_go2_recovery_ppo_runner_cfg()
  return replace(cfg, algorithm=replace(cfg.algorithm, entropy_coef=0.002))
