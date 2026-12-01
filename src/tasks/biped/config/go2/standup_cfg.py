"""Stand up from four legs onto the hind legs (Unitree-GO2-Biped-StandUp).

Same observations/actions/rewards as Unitree-GO2-Biped (so it resumes from a
Biped checkpoint and hands over to the biped hold policies), plus:
- 40 % of resets start in the quadruped default stance, 30 % part-way up,
  the rest on the hind legs as before, so one policy both rises and keeps
  standing;
- front feet may touch the ground (they do in the quadruped stance);
- a hind thigh torque penalty (1/10 of Cushion-Robust's; the rise is the hardest
  moment for the hind hip-pitch motors, notes/mjlab/07_biped.md).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.assets.robots.unitree_go2.go2_constants import INIT_STATE as GO2_QUAD_INIT

import src.tasks.biped.mdp as mdp

from .env_cfgs import GO2_BIPED_JOINT_POS, unitree_go2_biped_env_cfg

# v1 (quad 70 %, thigh torque -2e-3) never tried to rise from four legs
# (notes/mjlab/12): falling ends the episode, staying down is safe. v2 adds
# part-way-up starts (reverse curriculum) and a 10x weaker thigh torque penalty.
STANDUP_QUAD_PROB = 0.4
STANDUP_MID_PROB = 0.3
# v2 rose only to ~40 deg with the front feet planted ("sitting") from four
# legs, while it stood from part-way starts (front feet in the air). v3 adds a
# penalty per front foot on the ground so that sitting is not worth staying in.
STANDUP_FRONT_FOOT_WEIGHT = -0.5


def unitree_go2_biped_standup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_biped_env_cfg(play=play)

  cfg.events["reset_quad"] = EventTermCfg(
    func=mdp.reset_quad_stance,
    mode="reset",
    params={
      "joint_pos": dict(GO2_QUAD_INIT.joint_pos),
      "quad_prob": 1.0 if play else STANDUP_QUAD_PROB,
      "mid_prob": 0.0 if play else STANDUP_MID_PROB,
      "biped_joint_pos": dict(GO2_BIPED_JOINT_POS),
    },
  )

  # Front feet on the ground are allowed (quadruped stance); base, front
  # hips/thighs/shins and hind hips still end the episode.
  for s in cfg.scene.sensors:
    if s.name == "fall_ground_touch":
      s.primary.pattern = (
        r"^(base\d_collision|F[LR]_(hip|thigh|calf\d)_collision|R[LR]_hip_collision)$"
      )

  cfg.rewards["hind_thigh_torque"] = RewardTermCfg(
    func=mdp.joint_torques_l2,
    weight=-2e-4,
    params={
      "asset_cfg": SceneEntityCfg("robot", actuator_names=(r"R[LR]_thigh_joint",))
    },
  )

  cfg.rewards["front_feet_ground"] = RewardTermCfg(
    func=mdp.front_feet_on_ground, weight=STANDUP_FRONT_FOOT_WEIGHT
  )

  if play:
    cfg.episode_length_s = 10.0
  return cfg
