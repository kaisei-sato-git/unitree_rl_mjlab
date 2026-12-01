"""Landing task: from a tipping hind-leg stance (holding the cushion), put the
front legs down gently and stand on four legs.

The landing policy is switched in when the biped policy is about to fail
(notes/mjlab/11_biped_cushion_safe.md). It uses the Recovery task's
observations/actions (quadruped default pose), so it can start from a Recovery
checkpoint; only the reset and a few gentleness terms are new.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz

from .carry import _uniform, reset_robot_and_cushion

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _joint_targets(robot: Entity, joint_pos: dict[str, float], dev) -> torch.Tensor:
  import re

  q = torch.zeros(len(robot.joint_names), device=dev)
  for i, name in enumerate(robot.joint_names):
    for pat, val in joint_pos.items():
      if re.fullmatch(pat, name):
        q[i] = val
  return q


def reset_landing(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  joint_pos: dict[str, float],
  joint_noise: float,
  pitch_deg: tuple[float, float],
  roll_deg: float,
  lin_vel_xy: float,
  ang_vel_b: dict[str, tuple[float, float]],
  foot_clearance: float,
  hind_foot_geoms: tuple[str, ...],
  cushion: dict,
  fallen_prob: float = 0.0,
  fallen_height: tuple[float, float] = (0.42, 0.62),
  fallen_joint_noise: float = 1.0,
  fallen_cushion_xy: float = 0.3,
  fallen_cushion_z: float = 0.75,
  fallen_min_geom_z: float = 0.06,
  robot_name: str = "robot",
  load_name: str = "box",
) -> None:
  """Hind-leg stance holding the cushion, tilted and already moving.

  1. Joints = biped pose (front legs in the cushion pose) + U(+-joint_noise).
  2. Root nose-up by U(pitch_deg) (90 = vertical), roll +-roll_deg, any heading;
     the cushion is placed at its held position (reset_robot_and_cushion).
  3. Shift robot and cushion down so the lowest hind foot is foot_clearance
     above the ground (the base height depends on the pitch).
  4. Random velocities: world xy +-lin_vel_xy, base-frame angular velocity
     from ang_vel_b (y > 0 = tipping forward onto the front legs). The cushion
     moves with the robot (v + w x r).
  5. A fraction fallen_prob instead starts already fallen (like the Recovery
     task): any orientation, base dropped from U(fallen_height), joints =
     quadruped default + U(+-fallen_joint_noise), at rest. The cushion is
     dropped from fallen_cushion_z, up to +-fallen_cushion_xy from the base.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  env_ids = env_ids.to(env.device)
  robot: Entity = env.scene[robot_name]
  load: Entity = env.scene[load_name]
  n, dev = len(env_ids), env.device

  # 1. Joints.
  if not hasattr(env, "_landing_q"):
    env._landing_q = _joint_targets(robot, joint_pos, dev)
  q = env._landing_q.repeat(n, 1)
  q += (torch.rand_like(q) * 2 - 1) * joint_noise
  lim = robot.data.soft_joint_pos_limits[env_ids]
  q = torch.clamp(q, lim[..., 0], lim[..., 1])
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)

  # 2. Root pose + cushion at its held position.
  pose_range = {
    "roll": (-math.radians(roll_deg), math.radians(roll_deg)),
    "pitch": (-math.radians(pitch_deg[1]), -math.radians(pitch_deg[0])),
    "yaw": (-math.pi, math.pi),
  }
  reset_robot_and_cushion(env, env_ids, pose_range=pose_range, **cushion)

  # 3. Put the hind feet on the ground.
  env.sim.forward()
  gids, _ = robot.find_geoms(hind_foot_geoms)
  foot_z = robot.data.geom_pos_w[env_ids][:, gids, 2].min(dim=1).values
  dz = foot_z - foot_clearance
  root = torch.cat([robot.data.root_link_pose_w, robot.data.root_link_vel_w], 1)[env_ids].clone()
  root[:, 2] -= dz
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  lroot = torch.cat([load.data.root_link_pose_w, load.data.root_link_vel_w], 1)[env_ids].clone()
  lroot[:, 2] -= dz

  # 4. Velocities.
  v = torch.zeros(n, 3, device=dev)
  v[:, 0] = _uniform(-lin_vel_xy, lin_vel_xy, n, dev)
  v[:, 1] = _uniform(-lin_vel_xy, lin_vel_xy, n, dev)
  w_b = torch.stack(
    [_uniform(*ang_vel_b.get(k, (0.0, 0.0)), n, dev) for k in ("x", "y", "z")], dim=1
  )
  w = quat_apply(root[:, 3:7], w_b)
  robot.write_root_link_velocity_to_sim(torch.cat([v, w], dim=1), env_ids=env_ids)
  r = lroot[:, 0:3] - root[:, 0:3]
  lroot[:, 7:10] = v + torch.cross(w, r, dim=1)
  lroot[:, 10:13] = w
  load.write_root_state_to_sim(lroot, env_ids=env_ids)

  # 5. Already fallen.
  f = torch.rand(n, device=dev) < fallen_prob
  if f.any():
    ids, m = env_ids[f], int(f.sum())
    q = robot.data.default_joint_pos[ids].clone()
    q += (torch.rand_like(q) * 2 - 1) * fallen_joint_noise
    lim = robot.data.soft_joint_pos_limits[ids]
    q = torch.clamp(q, lim[..., 0], lim[..., 1])
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
    rs = torch.zeros(m, 13, device=dev)
    rs[:, 0:2] = env.scene.env_origins[ids, 0:2]
    rs[:, 2] = env.scene.env_origins[ids, 2] + _uniform(*fallen_height, m, dev)
    rs[:, 3:7] = quat_from_euler_xyz(
      _uniform(-math.pi, math.pi, m, dev),
      _uniform(-math.pi / 2, math.pi / 2, m, dev),
      _uniform(-math.pi, math.pi, m, dev),
    )
    robot.write_root_state_to_sim(rs, env_ids=ids)
    # Lift so that no collision geom center is below fallen_min_geom_z
    # (random orientations otherwise push legs into the ground).
    env.sim.forward()
    if not hasattr(env, "_landing_col_gids"):
      env._landing_col_gids, _ = robot.find_geoms((r".*_collision\d*",))
    gz = robot.data.geom_pos_w[ids][:, env._landing_col_gids, 2].min(dim=1).values
    rs[:, 2] += torch.clamp(fallen_min_geom_z + env.scene.env_origins[ids, 2] - gz, min=0.0)
    robot.write_root_state_to_sim(rs, env_ids=ids)
    ls = torch.zeros(m, 13, device=dev)
    ls[:, 0] = rs[:, 0] + _uniform(-fallen_cushion_xy, fallen_cushion_xy, m, dev)
    ls[:, 1] = rs[:, 1] + _uniform(-fallen_cushion_xy, fallen_cushion_xy, m, dev)
    ls[:, 2] = rs[:, 2] + fallen_cushion_z - fallen_height[0]
    ls[:, 3:7] = quat_from_euler_xyz(
      _uniform(-math.pi, math.pi, m, dev), _uniform(-0.3, 0.3, m, dev), _uniform(-math.pi, math.pi, m, dev)
    )
    load.write_root_state_to_sim(ls, env_ids=ids)
  env.sim.forward()


def contact_force_excess(
  env: ManagerBasedRlEnv, sensor_name: str, threshold: float
) -> torch.Tensor:
  """Sum over geoms (and substep history) of max(|F| - threshold, 0) [N].

  Penalizes slamming the front feet into the ground; normal standing loads
  (about 40 N per front foot) are below the threshold.
  """
  sensor = env.scene[sensor_name]
  data = sensor.data
  force = data.force_history if data.force_history is not None else data.force.unsqueeze(2)
  # force: [N, geoms, history, 3] (or [N, geoms, 1, 3])
  mag = torch.linalg.norm(force, dim=-1)
  return torch.clamp(mag - threshold, min=0.0).amax(dim=2).sum(dim=1)
