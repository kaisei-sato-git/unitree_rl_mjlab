"""Box carrying on the front legs while standing on the hind legs.

The box is a separate free-floating entity ("box"). At reset it is placed on
the front thighs at a fixed offset in the robot base frame, with the base
orientation. Its mass is randomized uniformly per episode (unknown to the
policy).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
)

from .rewards import base_high_up, is_biped_standing

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _uniform(lo: float, hi: float, n: int, device) -> torch.Tensor:
  return torch.rand(n, device=device) * (hi - lo) + lo


def reset_robot_and_box(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  box_offset: tuple[float, float, float],
  robot_name: str = "robot",
  box_name: str = "box",
) -> None:
  """Reset the robot root like reset_root_state_uniform, then put the box on it.

  Orientation = default * (roll, then pitch, then world yaw), as in
  reset_root_state_uniform. The box gets the base orientation and sits at
  base_pos + R_base @ box_offset, with zero velocity.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  robot: Entity = env.scene[robot_name]
  box: Entity = env.scene[box_name]
  n, dev = len(env_ids), env.device
  r = {k: pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")}

  root = robot.data.default_root_state[env_ids].clone()
  pos = root[:, 0:3] + env.scene.env_origins[env_ids]
  pos[:, 0] += _uniform(*r["x"], n, dev)
  pos[:, 1] += _uniform(*r["y"], n, dev)
  pos[:, 2] += _uniform(*r["z"], n, dev)
  delta = quat_from_euler_xyz(
    _uniform(*r["roll"], n, dev), _uniform(*r["pitch"], n, dev), _uniform(*r["yaw"], n, dev)
  )
  quat = quat_mul(root[:, 3:7], delta)
  zeros = torch.zeros(n, 6, device=dev)
  robot.write_root_state_to_sim(torch.cat([pos, quat, zeros], dim=-1), env_ids=env_ids)

  off = torch.tensor(box_offset, device=dev).expand(n, 3)
  box_pos = pos + quat_apply(quat, off)
  box.write_root_state_to_sim(torch.cat([box_pos, quat, zeros], dim=-1), env_ids=env_ids)


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def box_mass_uniform(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mass_range: tuple[float, float],
  asset_cfg: SceneEntityCfg,
) -> None:
  """Set the box mass uniformly in mass_range; inertia scales with the mass."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  box: Entity = env.scene[asset_cfg.name]
  bid = box.indexing.body_ids[0]
  model = env.sim.model
  default_mass = env.sim.get_default_field("body_mass")[bid]
  default_inertia = env.sim.get_default_field("body_inertia")[bid]
  mass = _uniform(*mass_range, len(env_ids), env.device)
  model.body_mass[env_ids, bid] = mass
  model.body_inertia[env_ids, bid] = default_inertia * (mass / default_mass)[:, None]


def box_offset_error(
  env: ManagerBasedRlEnv,
  box_offset: tuple[float, float, float],
  robot_name: str = "robot",
  box_name: str = "box",
) -> torch.Tensor:
  """Distance [m] of the box from its holding position, in the base frame."""
  robot: Entity = env.scene[robot_name]
  box: Entity = env.scene[box_name]
  rel_w = box.data.root_link_pos_w - robot.data.root_link_pos_w
  rel_b = quat_apply_inverse(robot.data.root_link_quat_w, rel_w)
  off = torch.tensor(box_offset, device=env.device)
  return torch.norm(rel_b - off, dim=1)


def box_held(
  env: ManagerBasedRlEnv,
  box_offset: tuple[float, float, float],
  std: float,
  min_height: float,
  height_std: float,
  min_pitch_deg: float = 70.0,
) -> torch.Tensor:
  """exp(-err^2 / std^2) of the box offset error, gated by standing."""
  err = box_offset_error(env, box_offset)
  held = torch.exp(-torch.square(err) / std**2)
  return held * base_high_up(env, min_height, height_std, min_pitch_deg)


def box_dropped(
  env: ManagerBasedRlEnv, box_offset: tuple[float, float, float], max_error: float
) -> torch.Tensor:
  """Terminate when the box is farther than max_error from its holding position."""
  return box_offset_error(env, box_offset) > max_error


def is_standing_with_box(
  env: ManagerBasedRlEnv,
  min_height: float,
  min_pitch_deg: float,
  box_offset: tuple[float, float, float],
  max_error: float,
) -> torch.Tensor:
  """1 when standing (see is_biped_standing) and the box is still held."""
  held = box_offset_error(env, box_offset) <= max_error
  return is_biped_standing(env, min_height, min_pitch_deg) * held.float()


##
# Varied loads: box / lying cylinder / sphere of random size, dropped onto the
# front legs at reset.
##

# Shape ids.
LOAD_BOX, LOAD_CYL, LOAD_SPH = 0, 1, 2
# Half size of the hidden (unused) geoms: small and inside the active geom.
_HIDDEN = 0.003


def _rot_from_euler(roll, pitch, yaw):
  return quat_from_euler_xyz(roll, pitch, yaw)


@requires_model_fields(
  "geom_size",
  "geom_rbound",
  "geom_aabb",
  "geom_rgba",
  "body_mass",
  "body_inertia",
  "body_iquat",
  recompute=RecomputeLevel.set_const,
)
def reset_robot_and_load(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  shape_probs: tuple[float, float, float],
  box_half_x: tuple[float, float],
  box_half_y: tuple[float, float],
  box_half_z: tuple[float, float],
  cyl_radius: tuple[float, float],
  cyl_half_len: tuple[float, float],
  sph_radius: tuple[float, float],
  rest: dict[str, tuple[float, ...]],
  drop_height: tuple[float, float],
  extra_drop_sph: float,
  jitter_y: float,
  jitter_z: float,
  max_rot_deg: float,
  mass_range: tuple[float, float],
  robot_name: str = "robot",
  load_name: str = "box",
) -> None:
  """Reset the robot root, pick a load shape/size/mass, and drop it on the front legs.

  The load entity has three geoms (box, cylinder with its axis along the base
  y axis, sphere) in this order. The chosen one gets its random size, the
  others shrink to _HIDDEN and become transparent.

  Resting position of the load center in the base frame (measured by dropping
  loads on a frozen robot, notes/mjlab/07_biped.md), with h = half extent
  along the base x axis:
    box: (rest["box"][0] + h, 0, rest["box"][1]),
    cylinder: (rest["cyl"][0] + r, 0, rest["cyl"][1]),
    sphere: (rest["sph"][0] + k (r - r0), 0, rest["sph"][1] + k (r - r0)),
            with rest["sph"] = (x0, z0, r0, k).
  This is stored in env.load_ref [N, 3] (used by rewards/terminations). The
  load starts at the rest position + drop_height along base x + jitter, with
  a random rotation of up to max_rot_deg about each base axis.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  env_ids = env_ids.to(env.device)
  robot: Entity = env.scene[robot_name]
  load: Entity = env.scene[load_name]
  n, dev = len(env_ids), env.device
  if not hasattr(env, "load_ref"):
    env.load_ref = torch.zeros(env.num_envs, 3, device=dev)
    env.load_shape = torch.zeros(env.num_envs, dtype=torch.long, device=dev)

  # --- Robot root (same as reset_robot_and_box). ---
  r = {k: pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
  root = robot.data.default_root_state[env_ids].clone()
  pos = root[:, 0:3] + env.scene.env_origins[env_ids]
  pos[:, 0] += _uniform(*r["x"], n, dev)
  pos[:, 1] += _uniform(*r["y"], n, dev)
  pos[:, 2] += _uniform(*r["z"], n, dev)
  quat = quat_mul(
    root[:, 3:7],
    _rot_from_euler(
      _uniform(*r["roll"], n, dev), _uniform(*r["pitch"], n, dev), _uniform(*r["yaw"], n, dev)
    ),
  )
  zeros = torch.zeros(n, 6, device=dev)
  robot.write_root_state_to_sim(torch.cat([pos, quat, zeros], dim=-1), env_ids=env_ids)

  # --- Shape and size. ---
  shape = torch.multinomial(torch.tensor(shape_probs, device=dev), n, replacement=True)
  is_box, is_cyl, is_sph = shape == LOAD_BOX, shape == LOAD_CYL, shape == LOAD_SPH
  bx, by, bz = (_uniform(*box_half_x, n, dev), _uniform(*box_half_y, n, dev), _uniform(*box_half_z, n, dev))
  cr, cl = _uniform(*cyl_radius, n, dev), _uniform(*cyl_half_len, n, dev)
  sr = _uniform(*sph_radius, n, dev)

  model = env.sim.model
  gids = load.indexing.geom_ids  # (box, cyl, sph)
  hid = torch.full((n,), _HIDDEN, device=dev)
  size_box = torch.stack([torch.where(is_box, bx, hid), torch.where(is_box, by, hid), torch.where(is_box, bz, hid)], 1)
  size_cyl = torch.stack([torch.where(is_cyl, cr, hid), torch.where(is_cyl, cl, hid), hid], 1)
  size_sph = torch.stack([torch.where(is_sph, sr, hid), hid, hid], 1)
  for gid, size, active in ((gids[0], size_box, is_box), (gids[1], size_cyl, is_cyl), (gids[2], size_sph, is_sph)):
    model.geom_size[env_ids, gid] = size
    rgba = model.geom_rgba[env_ids, gid].clone()
    rgba[:, 3] = active.float()
    model.geom_rgba[env_ids, gid] = rgba
  from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds

  _recompute_geom_bounds(
    env, env_ids.to(dtype=torch.int), SceneEntityCfg(load_name, geom_names=(".*",))
  )

  # --- Mass and inertia (body frame = base frame at placement; cylinder axis = y). ---
  bid = load.indexing.body_ids[0]
  m = _uniform(*mass_range, n, dev)
  i_box = torch.stack([by**2 + bz**2, bx**2 + bz**2, bx**2 + by**2], 1) * (m / 3.0)[:, None]
  i_cyl_perp = m * (3 * cr**2 + 4 * cl**2) / 12.0
  i_cyl = torch.stack([i_cyl_perp, m * cr**2 / 2.0, i_cyl_perp], 1)
  i_sph = (0.4 * m * sr**2)[:, None].expand(n, 3)
  inertia = torch.where(is_box[:, None], i_box, torch.where(is_cyl[:, None], i_cyl, i_sph))
  model.body_mass[env_ids, bid] = m
  model.body_inertia[env_ids, bid] = inertia
  iquat = torch.zeros(n, 4, device=dev)
  iquat[:, 0] = 1.0
  model.body_iquat[env_ids, bid] = iquat

  # --- Resting reference and drop. ---
  x0s, z0s, r0s, ks = rest["sph"]
  ref = torch.zeros(n, 3, device=dev)
  ref[:, 0] = torch.where(
    is_box, rest["box"][0] + bx, torch.where(is_cyl, rest["cyl"][0] + cr, x0s + ks * (sr - r0s))
  )
  ref[:, 2] = torch.where(
    is_box, torch.full_like(bx, rest["box"][1]),
    torch.where(is_cyl, torch.full_like(bx, rest["cyl"][1]), z0s + ks * (sr - r0s)),
  )
  env.load_ref[env_ids] = ref
  env.load_shape[env_ids] = shape

  start = ref.clone()
  start[:, 0] += _uniform(*drop_height, n, dev) + is_sph.float() * extra_drop_sph
  start[:, 1] += _uniform(-jitter_y, jitter_y, n, dev)
  start[:, 2] += _uniform(-jitter_z, jitter_z, n, dev)
  a = math.radians(max_rot_deg)
  load_quat = quat_mul(
    quat, _rot_from_euler(_uniform(-a, a, n, dev), _uniform(-a, a, n, dev), _uniform(-a, a, n, dev))
  )
  load_pos = pos + quat_apply(quat, start)
  load.write_root_state_to_sim(torch.cat([load_pos, load_quat, zeros], dim=-1), env_ids=env_ids)


def _load_rel_b(env: ManagerBasedRlEnv, robot_name: str = "robot", load_name: str = "box") -> torch.Tensor:
  robot: Entity = env.scene[robot_name]
  load: Entity = env.scene[load_name]
  rel_w = load.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(robot.data.root_link_quat_w, rel_w)


def load_ref_error(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Distance [m] of the load from its resting reference (env.load_ref), base frame."""
  ref = getattr(env, "load_ref", None)
  rel = _load_rel_b(env)
  if ref is None:
    return torch.zeros(env.num_envs, device=env.device)
  return torch.norm(rel - ref, dim=1)


def load_held(
  env: ManagerBasedRlEnv,
  std: float,
  min_height: float,
  height_std: float,
  min_pitch_deg: float = 70.0,
) -> torch.Tensor:
  """exp(-err^2 / std^2) of the load reference error, gated by standing."""
  held = torch.exp(-torch.square(load_ref_error(env)) / std**2)
  return held * base_high_up(env, min_height, height_std, min_pitch_deg)


def load_dropped(env: ManagerBasedRlEnv, max_error: float, min_base_x: float) -> torch.Tensor:
  """Load farther than max_error from its reference, or below the front thighs."""
  return (load_ref_error(env) > max_error) | (_load_rel_b(env)[:, 0] < min_base_x)


def is_standing_with_load(
  env: ManagerBasedRlEnv,
  min_height: float,
  min_pitch_deg: float,
  max_error: float,
  min_base_x: float,
) -> torch.Tensor:
  held = ~load_dropped(env, max_error, min_base_x)
  return is_biped_standing(env, min_height, min_pitch_deg) * held.float()


##
# Cushion: one soft ellipsoid of random size (+-10% per axis), dropped from
# ~10 cm onto the front legs.
##


@requires_model_fields(
  "geom_size",
  "geom_rbound",
  "geom_aabb",
  "body_mass",
  "body_inertia",
  "body_iquat",
  recompute=RecomputeLevel.set_const,
)
def reset_robot_and_cushion(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  semi_axes: tuple[float, float, float],
  size_scale: tuple[float, float],
  ref: tuple[float, float, float],
  start: tuple[float, float, float],
  jitter: tuple[float, float, float],
  max_rot_deg: float,
  mass_range: tuple[float, float],
  robot_name: str = "robot",
  load_name: str = "box",
) -> None:
  """Reset the robot root, randomize the cushion size/mass, and drop it.

  semi_axes: nominal ellipsoid semi-axes in the base frame (x up, y lateral,
  z backward). Each axis is scaled by U(size_scale). The cushion starts at
  start + (semi_x - nominal semi_x, 0, 0) + jitter (base frame), i.e. ~10 cm
  above where it first touches the front legs/head; env.load_ref = ref.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  env_ids = env_ids.to(env.device)
  robot: Entity = env.scene[robot_name]
  load: Entity = env.scene[load_name]
  n, dev = len(env_ids), env.device
  if not hasattr(env, "load_ref"):
    env.load_ref = torch.zeros(env.num_envs, 3, device=dev)

  r = {k: pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
  root = robot.data.default_root_state[env_ids].clone()
  pos = root[:, 0:3] + env.scene.env_origins[env_ids]
  pos[:, 0] += _uniform(*r["x"], n, dev)
  pos[:, 1] += _uniform(*r["y"], n, dev)
  pos[:, 2] += _uniform(*r["z"], n, dev)
  quat = quat_mul(
    root[:, 3:7],
    quat_from_euler_xyz(
      _uniform(*r["roll"], n, dev), _uniform(*r["pitch"], n, dev), _uniform(*r["yaw"], n, dev)
    ),
  )
  zeros = torch.zeros(n, 6, device=dev)
  robot.write_root_state_to_sim(torch.cat([pos, quat, zeros], dim=-1), env_ids=env_ids)

  # Size and inertia (solid ellipsoid: I_x = m (b^2 + c^2) / 5, ...).
  semi = torch.tensor(semi_axes, device=dev) * torch.stack(
    [_uniform(*size_scale, n, dev) for _ in range(3)], dim=1
  )
  gid = load.indexing.geom_ids[0]
  env.sim.model.geom_size[env_ids, gid] = semi
  from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds

  _recompute_geom_bounds(
    env, env_ids.to(dtype=torch.int), SceneEntityCfg(load_name, geom_names=(".*",))
  )
  bid = load.indexing.body_ids[0]
  m = _uniform(*mass_range, n, dev)
  a2, b2, c2 = semi[:, 0] ** 2, semi[:, 1] ** 2, semi[:, 2] ** 2
  env.sim.model.body_mass[env_ids, bid] = m
  env.sim.model.body_inertia[env_ids, bid] = torch.stack([b2 + c2, a2 + c2, a2 + b2], 1) * (m / 5.0)[:, None]
  iquat = torch.zeros(n, 4, device=dev)
  iquat[:, 0] = 1.0
  env.sim.model.body_iquat[env_ids, bid] = iquat

  env.load_ref[env_ids] = torch.tensor(ref, device=dev)
  st = torch.tensor(start, device=dev).repeat(n, 1)
  st[:, 0] += semi[:, 0] - semi_axes[0]
  for k in range(3):
    st[:, k] += _uniform(-jitter[k], jitter[k], n, dev)
  ang = math.radians(max_rot_deg)
  load_quat = quat_mul(
    quat,
    quat_from_euler_xyz(_uniform(-ang, ang, n, dev), _uniform(-ang, ang, n, dev), _uniform(-ang, ang, n, dev)),
  )
  load.write_root_state_to_sim(
    torch.cat([pos + quat_apply(quat, st), load_quat, zeros], dim=-1), env_ids=env_ids
  )
