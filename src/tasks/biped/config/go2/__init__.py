from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go2_biped_carry_env_cfg,
  unitree_go2_biped_carry_var_env_cfg,
  unitree_go2_biped_cushion_env_cfg,
  unitree_go2_biped_cushion_robust_env_cfg,
  unitree_go2_biped_cushion_walk_env_cfg,
  unitree_go2_biped_env_cfg,
)
from .rl_cfg import (
  unitree_go2_biped_cushion_ppo_runner_cfg,
  unitree_go2_biped_ppo_runner_cfg,
)

# VelocityOnPolicyRunner only adds ONNX export with metadata on save.
register_mjlab_task(
  task_id="Unitree-GO2-Biped",
  env_cfg=unitree_go2_biped_env_cfg(),
  play_env_cfg=unitree_go2_biped_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Same experiment name (go2_biped) so it can resume from Unitree-GO2-Biped runs.
register_mjlab_task(
  task_id="Unitree-GO2-Biped-Carry",
  env_cfg=unitree_go2_biped_carry_env_cfg(),
  play_env_cfg=unitree_go2_biped_carry_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Biped-CarryVar",
  env_cfg=unitree_go2_biped_carry_var_env_cfg(),
  play_env_cfg=unitree_go2_biped_carry_var_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Biped-Cushion",
  env_cfg=unitree_go2_biped_cushion_env_cfg(),
  play_env_cfg=unitree_go2_biped_cushion_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_cushion_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Biped-Cushion-Walk",
  env_cfg=unitree_go2_biped_cushion_walk_env_cfg(),
  play_env_cfg=unitree_go2_biped_cushion_walk_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_cushion_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Biped-Cushion-Robust",
  env_cfg=unitree_go2_biped_cushion_robust_env_cfg(),
  play_env_cfg=unitree_go2_biped_cushion_robust_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_cushion_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .landing_cfg import (  # noqa: E402
  unitree_go2_biped_landing_env_cfg,
  unitree_go2_biped_landing_ppo_runner_cfg,
  unitree_go2_biped_landing_wide_env_cfg,
)

register_mjlab_task(
  task_id="Unitree-GO2-Biped-Landing",
  env_cfg=unitree_go2_biped_landing_env_cfg(),
  play_env_cfg=unitree_go2_biped_landing_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_landing_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Biped-Landing-Wide",
  env_cfg=unitree_go2_biped_landing_wide_env_cfg(),
  play_env_cfg=unitree_go2_biped_landing_wide_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_landing_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from .standup_cfg import unitree_go2_biped_standup_env_cfg  # noqa: E402

# Same experiment (go2_biped): resumes from a Unitree-GO2-Biped checkpoint.
register_mjlab_task(
  task_id="Unitree-GO2-Biped-StandUp",
  env_cfg=unitree_go2_biped_standup_env_cfg(),
  play_env_cfg=unitree_go2_biped_standup_env_cfg(play=True),
  rl_cfg=unitree_go2_biped_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
