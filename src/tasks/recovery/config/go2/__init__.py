from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import unitree_go2_recovery_env_cfg
from .rl_cfg import unitree_go2_recovery_ppo_runner_cfg

# VelocityOnPolicyRunner only adds ONNX export with metadata on save; it does not
# depend on the velocity command, so it is reused here.
register_mjlab_task(
  task_id="Unitree-GO2-Recovery",
  env_cfg=unitree_go2_recovery_env_cfg(),
  play_env_cfg=unitree_go2_recovery_env_cfg(play=True),
  rl_cfg=unitree_go2_recovery_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
