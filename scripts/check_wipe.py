"""Check Unitree-GO2-Wipe-Stand before training (headless, zero actions).

1. The external wrench on FL_calf (force at the CoM + r x F) is equivalent to the
   force applied at the FL foot site (compared with mujoco.mj_applyFT on CPU).
2. The applied force is the opposite of the commanded force (yaw frame, fade-in).
3. Observation sizes, reward terms, base height, foot error, alive fraction.
Usage: python scripts/check_wipe.py [num_envs]
"""
import os, sys
from pathlib import Path
import mujoco
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import mjlab.tasks  # noqa
import src.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
torch.set_num_threads(1)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
TASK = os.environ.get("TASK", "Unitree-GO2-Wipe-Stand")
cfg = load_env_cfg(TASK)
cfg.seed = 0
cfg.scene.num_envs = N
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
robot = env.scene["robot"]
cmd = env.command_manager.get_term("foot")
env.reset()
print("obs dims:", {k: tuple(v.shape) for k, v in env.observation_manager.compute().items()})
print("pos cmd  min", cmd.pos_cmd.min(0).values.tolist(), "max", cmd.pos_cmd.max(0).values.tolist())
print("force cmd |F| mean %.1f N max %.1f N (curriculum scale %.2f)" % (
  cmd.force_cmd.norm(dim=1).mean(), cmd.force_cmd.norm(dim=1).max(), cmd._curriculum_scale()))

act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
alive = torch.ones(N, dtype=torch.bool, device=env.device)
for t in range(1, 101):
  _, rew, term, trunc, _ = env.step(act)
  alive &= ~(term | trunc)
  if t in (1, 50):
    rt = {n: round(float(env.reward_manager._step_reward[:, i].mean()), 3)
          for i, n in enumerate(env.reward_manager.active_terms)}
    print(f"step {t}: reward {rew.mean():.3f}\n  terms {rt}", flush=True)
  if t in (1, 25, 50, 100):
    h = robot.data.root_link_pos_w[:, 2]
    print(f"t={t*env.step_dt:4.2f}s alive {alive.float().mean()*100:5.1f}%  height {h.mean():.3f} "
          f"foot err {cmd.foot_pos_error().mean():.3f} m", flush=True)

# 2. applied force vs command (after the 1 s fade-in, envs that were not reset).
xfrc = env.sim.data.xfrc_applied[:, robot.indexing.body_ids[cmd.body_id]]
f_yaw = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), xfrc[:, :3])
ok = env.episode_length_buf * env.step_dt > 1.0
diff = (f_yaw + cmd.force_cmd)[ok].abs().max() if ok.any() else float("nan")
print(f"applied force = -command (yaw frame): max diff {float(diff):.2e} N over {int(ok.sum())} envs")

# 1. wrench equivalence on CPU with env 0's state.
m = env.sim.mj_model
d = mujoco.MjData(m)
d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
mujoco.mj_forward(m, d)
b = int(robot.indexing.body_ids[cmd.body_id])
s = int(robot.indexing.site_ids[cmd.site_id])
F = np.array([10.0, -20.0, 15.0])
q1 = np.zeros(m.nv); mujoco.mj_applyFT(m, d, F, np.zeros(3), d.site_xpos[s], b, q1)
T = np.cross(d.site_xpos[s] - d.xipos[b], F)
q2 = np.zeros(m.nv); mujoco.mj_applyFT(m, d, F, T, d.xipos[b], b, q2)
print(f"wrench equivalence (force at foot vs CoM + r x F): max diff {np.abs(q1 - q2).max():.2e}")
env.close()
