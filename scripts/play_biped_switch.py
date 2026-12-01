"""Play the biped cushion-hold policy with automatic switching to the landing policy.

Each robot stands on its hind legs holding the cushion (Unitree-GO2-Biped-Cushion,
no terminations). It is pushed once per episode (at `push_time_s`, random
direction, strength from the GUI slider) and switches to the landing policy
(for good, until the episode resets) when it tips:
  angle < fwd_deg (forward), angle > back_deg (leaning back) or |roll| > roll_deg,
with angle = base x above the horizontal (90 = vertical, > 90 = leaning back).
Same rule and action/observation conversion as scripts/eval_switch.py.

Usage (viser at http://localhost:8080):
  python scripts/play_biped_switch.py [--num-envs 8] [--push 1.0]
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_switch import load_actor  # noqa: E402

BIPED_CKPT = "logs/rsl_rl/go2_biped/2026-12-01_02-31-30_crobust4096_from800_it1000/model_1600.pt"
LANDING_CKPT = "logs/rsl_rl/go2_recovery/2026-12-01_14-51-06_landwide4096_from2998_it1500/model_4200.pt"
LAND_SCALE, BIPED_SCALE = 0.5, 0.25
BIPED, LAND = 0, 1


@dataclass(frozen=True)
class Cfg:
  biped_checkpoint: str = BIPED_CKPT
  landing_checkpoint: str = LANDING_CKPT
  num_envs: int = 8
  push: float = 1.0
  """Initial push speed [m/s] (changeable in the GUI)."""
  push_time_s: float = 4.0
  episode_s: float = 10.0
  fwd_deg: float = 60.0
  back_deg: float = 105.0
  roll_deg: float = 20.0
  device: str | None = None


class BipedLandingPolicy:
  def __init__(self, env, cfg: Cfg, device: str) -> None:
    from src.assets.robots.unitree_go2.go2_constants import INIT_STATE

    self.env, self.cfg, self.dev = env, cfg, device
    u = env.unwrapped
    self.u = u
    self.robot = u.scene["robot"]
    self.biped, _ = load_actor(cfg.biped_checkpoint, device)
    self.land, _ = load_actor(cfg.landing_checkpoint, device)
    term = u.action_manager.get_term("joint_pos")
    self.off_biped = term._offset[0].clone()
    self.off_quad = torch.zeros_like(self.off_biped)
    for i, name in enumerate(term._target_names):
      for pat, val in INIT_STATE.joint_pos.items():
        if re.fullmatch(pat, name):
          self.off_quad[i] = val
    self.quad_joint = torch.zeros(len(self.robot.joint_names), device=device)
    for i, name in enumerate(self.robot.joint_names):
      for pat, val in INIT_STATE.joint_pos.items():
        if re.fullmatch(pat, name):
          self.quad_joint[i] = val
    n = env.num_envs
    self.mode = torch.full((n,), BIPED, dtype=torch.long, device=device)
    self.pushed = torch.zeros(n, dtype=torch.bool, device=device)
    self.last = torch.zeros(n, self.off_biped.numel(), device=device)
    self.push_speed = cfg.push
    self.push_now = False
    self.on_change = None

  def _angles(self):
    g = self.robot.data.projected_gravity_b
    ang = torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2]))
    roll = torch.rad2deg(torch.asin(g[:, 1].clamp(-1, 1))).abs()
    return ang, roll

  def _push(self, mask: torch.Tensor) -> None:
    if not mask.any():
      return
    n = int(mask.sum())
    a = torch.rand(n, device=self.dev) * 2 * math.pi
    v = self.robot.data.root_link_vel_w.clone()
    v[mask, 0] += self.push_speed * torch.cos(a)
    v[mask, 1] += self.push_speed * torch.sin(a)
    self.robot.write_root_link_velocity_to_sim(v)

  @torch.no_grad()
  def __call__(self, obs: TensorDict) -> torch.Tensor:
    t = self.u.episode_length_buf
    fresh = t <= 1  # episode (re)started
    self.mode[fresh] = BIPED
    self.pushed[fresh] = False
    self.last[fresh] = 0.0

    due = (~self.pushed) & (t.float() * self.u.step_dt >= self.cfg.push_time_s)
    if self.push_now:
      due = torch.ones_like(due)
      self.push_now = False
    self._push(due)
    self.pushed |= due

    old = self.mode.clone()
    ang, roll = self._angles()
    tip = (ang < self.cfg.fwd_deg) | (ang > self.cfg.back_deg) | (roll > self.cfg.roll_deg)
    self.mode[(self.mode == BIPED) & tip & ~fresh] = LAND
    if self.on_change is not None and bool((old != self.mode).any() or fresh.any()):
      self.on_change(self.mode)

    actor = obs["actor"]
    act = self.biped(TensorDict({"policy": actor}, batch_size=actor.shape[:1]))
    d = self.robot.data
    lobs = torch.cat([d.root_link_ang_vel_b, d.projected_gravity_b, d.joint_pos - self.quad_joint, d.joint_vel, self.last], 1)
    la = self.land(TensorDict({"policy": lobs}, batch_size=actor.shape[:1]))
    land = (self.mode == LAND)[:, None]
    self.last = torch.where(land, la, torch.zeros_like(la))
    conv = (self.off_quad + LAND_SCALE * la - self.off_biped) / BIPED_SCALE
    return torch.where(land, conv, act)

  def reset(self) -> None:
    self.mode[:] = BIPED
    self.pushed[:] = False
    self.last[:] = 0.0


def main() -> None:
  import mjlab
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  import viser
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.viewer import ViserPlayViewer

  cfg = tyro.cli(Cfg, config=mjlab.TYRO_FLAGS)
  torch.set_num_threads(1)
  dev = cfg.device or "cuda:0"
  env_cfg = load_env_cfg("Unitree-GO2-Biped-Cushion", play=True)
  env_cfg.terminations = {"time_out": env_cfg.terminations["time_out"]}
  env_cfg.episode_length_s = cfg.episode_s
  env_cfg.scene.num_envs = cfg.num_envs
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=dev), clip_actions=None)
  policy = BipedLandingPolicy(env, cfg, dev)

  server = viser.ViserServer(label="go2-biped-landing")
  with server.gui.add_folder("Hold / Land (保持 / 着地)"):
    html = server.gui.add_html("")
    slider = server.gui.add_slider("押す強さ [m/s]", min=0.0, max=2.0, step=0.1, initial_value=cfg.push)
    btn = server.gui.add_button("今すぐ全員を押す")

  def show(mode: torch.Tensor) -> None:
    nl = int((mode == LAND).sum())
    html.content = (
      f'<div style="padding:4px">保持（二足）: <b style="color:#2e7d32">{mode.numel() - nl}</b> 体 / '
      f'着地に切替: <b style="color:#c62828">{nl}</b> 体<br>'
      f'<small>{cfg.push_time_s:.0f} 秒目に自動で押す。切替条件: 前 &lt; {cfg.fwd_deg:.0f}°、'
      f'後ろ &gt; {cfg.back_deg:.0f}°、横 &gt; {cfg.roll_deg:.0f}°</small></div>'
    )

  @slider.on_update
  def _(_) -> None:
    policy.push_speed = float(slider.value)

  @btn.on_click
  def _(_) -> None:
    policy.push_now = True

  policy.on_change = show
  show(policy.mode)
  try:
    ViserPlayViewer(env, policy, viser_server=server).run()
  finally:
    env.close()


if __name__ == "__main__":
  main()
