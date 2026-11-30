from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go2_flat_env_cfg,
  unitree_go2_rough_blind_env_cfg,
  unitree_go2_rough_blind_gradual_env_cfg,
  unitree_go2_rough_blind_lenient_env_cfg,
  unitree_go2_rough_blind_stairs15_env_cfg,
  unitree_go2_rough_blind_stairs15_v15_env_cfg,
  unitree_go2_rough_blind_stairs20_env_cfg,
  unitree_go2_rough_env_cfg,
  unitree_go2_stairs_play_env_cfg,
)
from .rl_cfg import unitree_go2_ppo_runner_cfg

register_mjlab_task(
  task_id="Unitree-GO2-Rough",
  env_cfg=unitree_go2_rough_env_cfg(),
  play_env_cfg=unitree_go2_rough_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Flat",
  env_cfg=unitree_go2_flat_env_cfg(),
  play_env_cfg=unitree_go2_flat_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Rough-Blind",
  env_cfg=unitree_go2_rough_blind_env_cfg(),
  play_env_cfg=unitree_go2_rough_blind_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Play-only: evaluate Rough-Blind policies on steep stairs (5-10 cm steps).
# Training on this task is not intended; env_cfg is the normal Rough-Blind one.
register_mjlab_task(
  task_id="Unitree-GO2-Rough-Blind-Stairs",
  env_cfg=unitree_go2_rough_blind_env_cfg(),
  play_env_cfg=unitree_go2_stairs_play_env_cfg(),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Rough-Blind-Gradual",
  env_cfg=unitree_go2_rough_blind_gradual_env_cfg(),
  play_env_cfg=unitree_go2_rough_blind_gradual_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Rough-Blind-Lenient",
  env_cfg=unitree_go2_rough_blind_lenient_env_cfg(),
  play_env_cfg=unitree_go2_rough_blind_lenient_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Rough-Blind-Stairs15",
  env_cfg=unitree_go2_rough_blind_stairs15_env_cfg(),
  play_env_cfg=unitree_go2_rough_blind_stairs15_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Rough-Blind-Stairs15-V15",
  env_cfg=unitree_go2_rough_blind_stairs15_v15_env_cfg(),
  play_env_cfg=unitree_go2_rough_blind_stairs15_v15_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Rough-Blind-Stairs20",
  env_cfg=unitree_go2_rough_blind_stairs20_env_cfg(),
  play_env_cfg=unitree_go2_rough_blind_stairs20_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
