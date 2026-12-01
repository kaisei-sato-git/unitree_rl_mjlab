"""Export a checkpoint for the C++ deploy (deploy/robots/go2): ONNX + deploy.yaml.

Usage:
  python scripts/export_deploy.py <task> <ckpt.pt> <policy_dir> [--zero-command]

Writes <policy_dir>/exported/policy.onnx and <policy_dir>/params/deploy.yaml in
the layout State_RLBase reads (same format as the official velocity/v0), then
checks:
  - the action offset equals the robot default pose (joint_pos_rel in C++
    subtracts default_joint_pos, the action adds offset; both are one list);
  - ONNX (onnxruntime) output == torch policy output on real observations;
  - the observation rebuilt the C++ way from the robot state == the env's
    actor observation (noise off), for a few steps of the policy running.
--zero-command: the velocity command ranges are [0, 0] (biped policies were
trained with zero command; the joystick sticks must not leak in).
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import mjlab  # noqa: E402,F401
import mjlab.tasks  # noqa: E402,F401
import src.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.rl.exporter_utils import get_base_metadata  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

torch.set_num_threads(1)
# mjlab names -> names registered in deploy/include/isaaclab/.../observations.h
OBS_NAME = {
  "base_ang_vel": "base_ang_vel",
  "projected_gravity": "projected_gravity",
  "command": "velocity_commands",
  "phase": "gait_phase",
  "joint_pos": "joint_pos_rel",
  "joint_vel": "joint_vel_rel",
  "actions": "last_action",
}
# Unitree SDK motor order: FR, FL, RR, RL (hip, thigh, calf each).
SDK_LEG = {"FR": 0, "FL": 1, "RR": 2, "RL": 3}
SDK_PART = {"hip": 0, "thigh": 1, "calf": 2}


def flow(x):
  """yaml flow-style list."""
  return [round(float(v), 6) for v in x]


def main() -> None:
  task, ckpt, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
  zero_cmd = "--zero-command" in sys.argv
  dev = "cuda:0"
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 1
  cfg.observations["actor"].enable_corruption = False
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=None)
  u = env.unwrapped
  robot = u.scene["robot"]
  term = u.action_manager.get_term("joint_pos")
  names = list(robot.joint_names)
  assert list(term._target_names) == names, "action order != joint order"
  offset = term._offset[0].cpu().numpy()
  default = robot.data.default_joint_pos[0].cpu().numpy()
  assert np.allclose(offset, default), f"offset {offset} != default {default}"
  scale = term._scale
  scale = [float(scale)] * len(names) if not torch.is_tensor(scale) else scale.flatten().tolist()
  if len(scale) == 1:
    scale = scale * len(names)

  meta = get_base_metadata(u, "local")
  ids_map = []
  for n in names:
    leg, part = n.split("_")[0], n.split("_")[1]
    ids_map.append(SDK_LEG[leg] * 3 + SDK_PART[part])

  obs_cfg = {}
  for t in u.observation_manager.active_terms["actor"]:
    tc = u.observation_manager.get_term_cfg("actor", t)
    assert tc.scale is None and tc.clip is None, f"{t}: scale/clip not handled"
    dim = {"base_ang_vel": 3, "projected_gravity": 3, "command": 3, "phase": 2}.get(t, len(names))
    entry = {"params": {}, "clip": None, "scale": [1.0] * dim, "history_length": 1}
    if t == "phase":
      entry["params"] = {"period": float(tc.params.get("period", 0.6))}
    if t == "command":
      entry["params"] = {"command_name": "base_velocity"}
    obs_cfg[OBS_NAME[t]] = entry
  assert cfg.observations["actor"].history_length in (None, 1)

  ranges = {"lin_vel_x": [0.0, 0.0], "lin_vel_y": [0.0, 0.0], "ang_vel_z": [0.0, 0.0]}
  if not zero_cmd and "twist" in u.command_manager.active_terms:
    r = u.command_manager.get_term("twist").cfg.ranges
    ranges = {"lin_vel_x": list(r.lin_vel_x), "lin_vel_y": list(r.lin_vel_y), "ang_vel_z": list(r.ang_vel_z)}

  deploy = {
    "joint_ids_map": ids_map,
    "step_dt": float(u.step_dt),
    "stiffness": flow(meta["joint_stiffness"]),
    "damping": flow(meta["joint_damping"]),
    "default_joint_pos": flow(default),
    "commands": {"base_velocity": {"ranges": {**{k: flow(v) for k, v in ranges.items()}, "heading": None}}},
    "actions": {
      "JointPositionAction": {
        "clip": None,
        "joint_names": [".*"],
        "scale": flow(scale),
        "offset": flow(offset),
        "joint_ids": None,
      }
    },
    "observations": obs_cfg,
  }
  (out / "params").mkdir(parents=True, exist_ok=True)
  (out / "exported").mkdir(parents=True, exist_ok=True)

  class Flow(yaml.SafeDumper):
    pass

  def list_rep(d, data):
    return d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)

  Flow.add_representer(list, list_rep)
  text = f"# task: {task}\n# checkpoint: {ckpt}\n" + yaml.dump(deploy, Dumper=Flow, sort_keys=False)
  (out / "params" / "deploy.yaml").write_text(text)

  # Export ONNX.
  runner_cfg = asdict(load_rl_cfg(task))
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, runner_cfg, device=dev)
  runner.load(str(REPO / ckpt), load_cfg={"actor": True}, strict=True, map_location=dev)
  MjlabOnPolicyRunner.export_policy_to_onnx(runner, str(out / "exported"), "policy.onnx")
  policy = runner.get_inference_policy(device=dev)

  # Checks: ONNX vs torch, and C++-style observation vs env observation.
  import onnxruntime as ort

  sess = ort.InferenceSession(str(out / "exported" / "policy.onnx"))
  in_name = sess.get_inputs()[0].name
  obs, _ = env.reset()
  d = robot.data
  default_t = robot.data.default_joint_pos
  last = torch.zeros(1, len(names), device=dev)
  max_onnx, max_obs = 0.0, 0.0
  term_diff = {}
  with torch.no_grad():
    for step in range(100):
      a = policy(obs)
      o = obs["actor"]
      ao = sess.run(None, {in_name: o.cpu().numpy().astype(np.float32)})[0]
      max_onnx = max(max_onnx, float(np.abs(ao - a.cpu().numpy()).max()))
      parts = []
      for t in u.observation_manager.active_terms["actor"]:
        if t == "base_ang_vel":
          parts.append(d.root_link_ang_vel_b)
        elif t == "projected_gravity":
          parts.append(d.projected_gravity_b)
        elif t == "command":
          parts.append(torch.zeros(1, 3, device=dev) if zero_cmd else u.command_manager.get_command("twist"))
        elif t == "phase":
          parts.append(o[:, 9:11])  # gait phase: copied (C++ uses its own clock)
        elif t == "joint_pos":
          parts.append(d.joint_pos - default_t)
        elif t == "joint_vel":
          parts.append(d.joint_vel)
        elif t == "actions":
          parts.append(last)
      cpp = torch.cat(parts, 1)
      max_obs = max(max_obs, float((cpp - o).abs().max()))
      i = 0
      for t, p_ in zip(u.observation_manager.active_terms["actor"], parts):
        w = p_.shape[1]
        term_diff[t] = max(term_diff.get(t, 0.0), float((cpp[:, i:i + w] - o[:, i:i + w]).abs().max()))
        i += w
      last = a.clone()
      obs, _, dones, _ = env.step(a)
      last[dones > 0] = 0.0  # the env reset (fell): last action restarts at 0
  print(f"{task}: obs {tuple(o.shape)}  ONNX-vs-torch max |diff| {max_onnx:.2e}  C++-obs-vs-env max |diff| {max_obs:.2e}")
  print("  per term:", {k: f"{v:.1e}" for k, v in term_diff.items()})
  print(f"wrote {out}/exported/policy.onnx and {out}/params/deploy.yaml")
  env.close()


if __name__ == "__main__":
  main()
