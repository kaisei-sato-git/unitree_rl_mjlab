"""RL configuration for Unitree GO2 hind-leg biped task."""

from dataclasses import replace

from mjlab.rl import RslRlOnPolicyRunnerCfg
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg


def unitree_go2_biped_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Same PPO settings as GO2 velocity tracking, separate log directory."""
  return replace(
    unitree_go2_ppo_runner_cfg(),
    experiment_name="go2_biped",
    max_iterations=3000,
  )


def unitree_go2_biped_cushion_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Lower entropy bonus: with 0.01 the action std grew 0.68 -> 1.03 in the
  CarryVar run and the policy shook the load off (notes/mjlab/08)."""
  cfg = unitree_go2_biped_ppo_runner_cfg()
  return replace(cfg, algorithm=replace(cfg.algorithm, entropy_coef=0.002))
