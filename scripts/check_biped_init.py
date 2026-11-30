"""Check the initial state of Unitree-GO2-Biped (headless, zero actions).

Zero action = hold the biped default pose with the PD controller (no balancing).
Prints, at reset and over time: base pitch, base height, alive fraction, and the
terminations / reward terms of the first steps.
Usage: TASK=Unitree-GO2-Biped-Carry python scripts/check_biped_init.py [num_envs]
(TASK defaults to Unitree-GO2-Biped; with a box, also prints the box offset error.)
"""
import math, os, sys
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import mjlab.tasks  # noqa
import src.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
torch.set_num_threads(1)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
TASK = os.environ.get("TASK", "Unitree-GO2-Biped")
cfg = load_env_cfg(TASK)
cfg.seed = 0
cfg.scene.num_envs = N
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
robot = env.scene["robot"]
env.reset()
def state(tag):
  pitch = torch.rad2deg(torch.asin((-robot.data.projected_gravity_b[:, 0]).clamp(-1, 1)))
  h = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  print(f"{tag}: pitch {pitch.min():5.1f}..{pitch.max():5.1f} deg (mean {pitch.mean():5.1f}), "
        f"height {h.min():.3f}..{h.max():.3f} m", flush=True)
  if "box" in env.scene.entities:
    from src.tasks.biped.config.go2.env_cfgs import GO2_BOX_OFFSET
    from src.tasks.biped.mdp import box_offset_error, load_ref_error
    e = load_ref_error(env) if hasattr(env, "load_ref") else box_offset_error(env, GO2_BOX_OFFSET)
    if hasattr(env, "load_shape"):
      print("   shapes box/cyl/sph:", [int((env.load_shape == k).sum()) for k in range(3)])
    m = env.sim.model.body_mass[:, env.scene["box"].indexing.body_ids[0]]
    print(f"   box offset error {e.min():.3f}..{e.max():.3f} m (mean {e.mean():.3f}), box mass {m.min():.2f}..{m.max():.2f} kg", flush=True)
state("reset")
print("obs dims:", {k: tuple(v.shape) for k, v in env.observation_manager.compute().items()})
alive = torch.ones(N, dtype=torch.bool, device=env.device)
act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
for t in range(1, 251):
  _, rew, term, trunc, extras = env.step(act)
  alive &= ~(term | trunc)
  if t in (1, 2, 5):
    terms = {k: float(v.float().mean()) for k, v in env.termination_manager._term_dones.items()} \
      if hasattr(env.termination_manager, "_term_dones") else {}
    rt = {n: round(float(env.reward_manager._step_reward[:, i].mean()), 4)
          for i, n in enumerate(env.reward_manager.active_terms)}
    print(f"step {t}: reward {rew.mean():.4f}, terms {terms}\n  reward terms(per step) {rt}", flush=True)
  if t in (1, 25, 50, 100, 250):
    state(f"t={t*0.02:4.2f}s alive {alive.float().mean()*100:5.1f}%")
env.close()
