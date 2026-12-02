"""RL configuration for Unitree GO2 front-leg pushing (wipe) tasks."""

from dataclasses import replace

from mjlab.rl import RslRlOnPolicyRunnerCfg
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg


def unitree_go2_wipe_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Same PPO settings as GO2 velocity tracking, separate log directory.

  Entropy 0.002 as in the cushion tasks (0.01 made the action noise grow and
  shake the load; notes/mjlab/08)."""
  cfg = unitree_go2_ppo_runner_cfg()
  return replace(
    cfg,
    experiment_name="go2_wipe",
    max_iterations=1500,
    algorithm=replace(cfg.algorithm, entropy_coef=0.002),
  )
