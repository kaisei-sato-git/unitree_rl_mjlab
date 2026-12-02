from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import unitree_go2_wipe_stand_env_cfg, unitree_go2_wipe_wall_test_env_cfg
from .rl_cfg import unitree_go2_wipe_ppo_runner_cfg

# VelocityOnPolicyRunner only adds ONNX export with metadata on save.
register_mjlab_task(
  task_id="Unitree-GO2-Wipe-Stand",
  env_cfg=unitree_go2_wipe_stand_env_cfg(),
  play_env_cfg=unitree_go2_wipe_stand_env_cfg(play=True),
  rl_cfg=unitree_go2_wipe_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Viewing only: push a wall with the Wipe-Stand policy (play with its checkpoint).
for _wipe, _id in ((False, "Unitree-GO2-Wipe-WallTest"), (True, "Unitree-GO2-Wipe-WallTest-Wipe")):
  register_mjlab_task(
    task_id=_id,
    env_cfg=unitree_go2_wipe_wall_test_env_cfg(wipe=_wipe),
    play_env_cfg=unitree_go2_wipe_wall_test_env_cfg(play=True, wipe=_wipe),
    rl_cfg=unitree_go2_wipe_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
