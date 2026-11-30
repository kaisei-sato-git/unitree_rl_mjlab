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
