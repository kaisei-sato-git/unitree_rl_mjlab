"""Unitree GO2 velocity environment configurations."""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from src.assets.robots import (
  get_go2_robot_cfg,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import (
  configure_foot_height_sensor,
  make_velocity_env_cfg,
)


def unitree_go2_rough_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree GO2 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  # Let MuJoCo-Warp 3.11 size the contact buffer from the compiled model.
  cfg.sim.nconmax = None

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}

  # Set raycast sensor frame to GO2 base_link.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"

  foot_names = ("FR", "FL", "RR", "RL")
  site_names = ("FR", "FL", "RR", "RL")
  configure_foot_height_sensor(cfg, site_names)
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      # Grab all collision geoms...
      pattern=r".*_collision\d*$",
      # Except for the foot geoms.
      exclude=tuple(geom_names),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    nonfoot_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.1,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.15,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }

  cfg.rewards["foot_gait"].params["offset"] = [0.0, 0.5, 0.5, 0.0]
  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": nonfoot_ground_cfg.name, "force_threshold": 10.0},
  )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_go2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree GO2 flat terrain velocity configuration."""
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s
    for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan")
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.observations["critic"].terms["foot_height"].params.pop("sensor_name", None)
  cfg.rewards["foot_clearance"].params.pop("height_sensor_name", None)

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg


def unitree_go2_rough_blind_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree GO2 rough terrain velocity configuration without height scan.

  Same terrain, rewards and curriculum as the rough task, but the actor (policy)
  does not observe the terrain height scan, so the policy can run on the real
  robot without an elevation map. The critic still observes the height scan
  (asymmetric actor-critic), which only matters during training.
  """
  cfg = unitree_go2_rough_env_cfg(play=play)
  del cfg.observations["actor"].terms["height_scan"]

  # Fit on a 6 GB GPU. With ccd_iterations=500 and the auto-sized contact buffer
  # (~128 contacts per world), the CCD/EPA scratch buffers need ~25 GB at 4096
  # envs. Measured contacts on rough terrain: ~4 per world on average, ~10 max.
  # The contact arrays are shared across worlds, so 24 per world leaves margin.
  # 50 iterations is the mjlab default and above MuJoCo's CPU default (35).
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.nconmax = 24
  if play:
    # Play runs few envs, so memory is not a concern. The initial state can have
    # more contacts than 24 (61 measured on the stairs-only play terrain).
    cfg.sim.nconmax = None
  return cfg


def unitree_go2_stairs_play_env_cfg() -> ManagerBasedRlEnvCfg:
  """Play-only Rough-Blind configuration with steep stairs on every patch.

  The normal play terrain samples a random terrain type and a uniform random
  difficulty for each of the 25 patches, so high stairs may barely appear. Here
  every patch is a stair pyramid (half up, half down) with difficulty 0.5-1.0,
  i.e. step heights of 5-10 cm (the training maximum is 10 cm).
  """
  cfg = unitree_go2_rough_blind_env_cfg(play=True)
  assert cfg.scene.terrain is not None
  gen = cfg.scene.terrain.terrain_generator
  assert gen is not None
  # Build a new dict: the generator config is a shallow copy of
  # ROUGH_TERRAINS_CFG, so mutating sub_terrains in place would change it too.
  gen.sub_terrains = {
    "pyramid_stairs": replace(gen.sub_terrains["pyramid_stairs"], proportion=0.5),
    "pyramid_stairs_inv": replace(
      gen.sub_terrains["pyramid_stairs_inv"], proportion=0.5
    ),
  }
  gen.difficulty_range = (0.5, 1.0)
  return cfg


# Iterations between velocity curriculum stages and the PPO rollout length
# (num_steps_per_env), used to convert iterations to env steps.
_GRADUAL_STAGE_ITERS = 500
_STEPS_PER_ITER = 24


def unitree_go2_rough_blind_gradual_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Rough-Blind with a finer velocity command curriculum.

  The default curriculum widens the command range in one jump at iteration 5000
  (forward -0.5..1.0 -> -1.0..2.0 m/s, lateral +-0.5 -> +-1.0 m/s). On rough
  terrain without a height scan this made tracking collapse right after the
  jump. Here the range grows by 0.2 m/s forward (0.1 m/s backward and lateral)
  every 500 iterations, from iteration 5000 to 7500, ending at the same range.
  The stages use the absolute step counter, which a resumed run restores from
  the checkpoint.
  """
  cfg = unitree_go2_rough_blind_env_cfg(play=play)
  if "command_vel" in cfg.curriculum:  # Play mode clears all curricula.
    stages: list[dict] = [
      {
        "step": 0,
        "lin_vel_x": (-0.5, 1.0),
        "lin_vel_y": (-0.5, 0.5),
        "ang_vel_z": (-1.0, 1.0),
      }
    ]
    for k in range(1, 6):
      it = 5000 + (k - 1) * _GRADUAL_STAGE_ITERS
      stages.append(
        {
          "step": it * _STEPS_PER_ITER,
          "lin_vel_x": (-0.5 - 0.1 * k, 1.0 + 0.2 * k),
          "lin_vel_y": (-0.5 - 0.1 * k, 0.5 + 0.1 * k),
        }
      )
    cfg.curriculum["command_vel"].params["velocity_stages"] = stages
  return cfg


def unitree_go2_rough_blind_lenient_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Rough-Blind with lenient contact termination and a capped command range.

  - Termination: only base (trunk) contact with the terrain ends the episode
    (plus the 70 deg fell_over check). Hip/thigh/calf contacts, e.g. shins
    bumping stair edges, are penalized instead, so the policy can learn to
    recover from stumbles.
  - Commands: fixed at forward -0.7..1.4 m/s and lateral +-0.7 m/s. In the
    Gradual run the terrain level kept rising up to 1.4 m/s and collapsed
    once the range reached 1.6 m/s.
  """
  cfg = unitree_go2_rough_blind_env_cfg(play=play)

  # Split the non-foot contact sensor into base (terminate) and legs (penalty).
  sensors = list(cfg.scene.sensors or ())
  idx = next(i for i, s in enumerate(sensors) if s.name == "nonfoot_ground_touch")
  nonfoot = sensors[idx]
  assert isinstance(nonfoot, ContactSensorCfg)
  base_touch = replace(
    nonfoot,
    name="base_ground_touch",
    primary=replace(nonfoot.primary, pattern=r".*base\d_collision$", exclude=()),
  )
  leg_touch = replace(
    nonfoot,
    name="leg_ground_touch",
    primary=replace(
      nonfoot.primary,
      pattern=r".*(FL|FR|RL|RR)_(hip|thigh|calf\d)_collision$",
      exclude=(),
    ),
  )
  sensors[idx : idx + 1] = [base_touch, leg_touch]
  cfg.scene.sensors = tuple(sensors)

  cfg.terminations["illegal_contact"].params["sensor_name"] = base_touch.name
  # Counts substeps (0-4 per step) with any leg contact force above 10 N.
  cfg.rewards["leg_contact"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": leg_touch.name, "force_threshold": 10.0},
  )

  # A diverged physics state (NaN/Inf) in one of the 4096 worlds stopped the
  # Stairs15-V15 run at iteration ~11006 (rsl-rl raises on NaN observations).
  # End such episodes so the world is fully reset (mjwarp.reset_data), and
  # sanitize observations as a fallback; "warn" prints each occurrence.
  # Rewards are already sanitized by the reward manager.
  cfg.terminations["nan_state"] = TerminationTermCfg(func=envs_mdp.nan_detection)
  for group in cfg.observations.values():
    group.nan_policy = "warn"

  if "command_vel" in cfg.curriculum:  # Play mode clears all curricula.
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {
        "step": 0,
        "lin_vel_x": (-0.7, 1.4),
        "lin_vel_y": (-0.7, 0.7),
        "ang_vel_z": (-1.0, 1.0),
      }
    ]
  return cfg


def _use_tall_stairs_terrain(
  cfg: ManagerBasedRlEnvCfg, max_step: float, num_rows: int
) -> None:
  """Stairs up to `max_step` [m] in `num_rows` curriculum rows.

  Row r has difficulty r / (num_rows - 1) and the step height grows linearly with
  it, so choose num_rows ~ max_step / 1 cm to keep about 1 cm per row (the
  default is 10 rows up to 10 cm). Other terrain types reach their old maximum
  at the last row. Use an even num_rows: see the Stairs15 config.
  """
  assert cfg.scene.terrain is not None
  gen = cfg.scene.terrain.terrain_generator
  assert gen is not None
  # New dict: sub_terrains is shared with ROUGH_TERRAINS_CFG (shallow copy).
  subs = dict(gen.sub_terrains)
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    subs[name] = replace(subs[name], step_height_range=(0.0, max_step))
  gen.sub_terrains = subs
  gen.num_rows = num_rows


def _use_stairs_play_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
  """Play terrain: stairs only (half up, half down), difficulty 0.5-1.0."""
  assert cfg.scene.terrain is not None
  gen = cfg.scene.terrain.terrain_generator
  assert gen is not None
  gen.num_rows = 5
  gen.sub_terrains = {
    "pyramid_stairs": replace(gen.sub_terrains["pyramid_stairs"], proportion=0.5),
    "pyramid_stairs_inv": replace(
      gen.sub_terrains["pyramid_stairs_inv"], proportion=0.5
    ),
  }
  gen.difficulty_range = (0.5, 1.0)


def unitree_go2_rough_blind_stairs20_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Rough-Blind-Lenient with stairs up to 20 cm and higher foot clearance.

  - Terrain: stair step height 0-20 cm over 20 curriculum rows (was 0-10 cm
    over 10 rows), so the terrain curriculum keeps the same ~1 cm step per level.
  - foot_clearance target 0.10 -> 0.15 m: the reward penalizes swing feet that
    deviate from the target height, which would discourage lifting the feet
    high enough for tall steps.
  - Play: stairs only, difficulty 0.5-1.0 (10-20 cm steps).
  """
  cfg = unitree_go2_rough_blind_lenient_env_cfg(play=play)
  _use_tall_stairs_terrain(cfg, max_step=0.2, num_rows=20)
  cfg.rewards["foot_clearance"].params["target_height"] = 0.15
  if play:
    _use_stairs_play_terrain(cfg)
  return cfg


def unitree_go2_rough_blind_stairs15_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Rough-Blind-Lenient with stairs up to 15 cm and a faster command range.

  - Terrain: stair step height 0-15 cm over 16 curriculum rows (1.0 cm/row).
    The 20 cm run (Stairs20) plateaued at ~5 cm and then degraded.
  - foot_clearance stays at the default 0.10 m (Stairs20 used 0.15 m without
    a visible gain).
  - Commands: forward max 1.4 m/s, then +0.1 m/s every 500 iterations from
    iteration 9500 to 2.0 m/s at iteration 12000 (backward and lateral stay
    at 0.7 m/s). Evaluation showed the blind policy climbs by momentum: on
    10 cm steps 11% got over at 0.8 m/s and 56% at 1.2 m/s. Stage steps use
    the absolute step counter restored from the checkpoint (model_8999 of the
    Lenient run: 216072 steps = iteration ~9003).
  - Play: stairs only, difficulty 0.5-1.0 (7.5-15 cm steps).
  """
  cfg = unitree_go2_rough_blind_lenient_env_cfg(play=play)
  # 16 rows: 1.0 cm per row. An odd row count puts a tile center (the top of a
  # stair pyramid) at the world origin, where the robot is placed when the sim
  # is created; that start state had 62 contacts, above nconmax = 24.
  _use_tall_stairs_terrain(cfg, max_step=0.15, num_rows=16)
  if "command_vel" in cfg.curriculum:  # Play mode clears all curricula.
    stages: list[dict] = [
      {
        "step": 0,
        "lin_vel_x": (-0.7, 1.4),
        "lin_vel_y": (-0.7, 0.7),
        "ang_vel_z": (-1.0, 1.0),
      }
    ]
    for k in range(1, 7):
      it = 9500 + (k - 1) * _GRADUAL_STAGE_ITERS
      stages.append(
        {"step": it * _STEPS_PER_ITER, "lin_vel_x": (-0.7, 1.4 + 0.1 * k)}
      )
    cfg.curriculum["command_vel"].params["velocity_stages"] = stages
  if play:
    _use_stairs_play_terrain(cfg)
    twist = cfg.commands["twist"]
    twist.ranges = replace(twist.ranges, lin_vel_x=(-0.7, 2.0))
  return cfg


def unitree_go2_rough_blind_stairs15_v15_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stairs15 with the forward command capped at a fixed 1.5 m/s.

  In the Stairs15 run the terrain level peaked right after the cap reached
  1.6 m/s (iteration 10000) and then collapsed. This keeps the last stage that
  worked (1.5 m/s) for the whole run, so only the terrain keeps getting harder.
  """
  cfg = unitree_go2_rough_blind_stairs15_env_cfg(play=play)
  if "command_vel" in cfg.curriculum:  # Play mode clears all curricula.
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {
        "step": 0,
        "lin_vel_x": (-0.7, 1.5),
        "lin_vel_y": (-0.7, 0.7),
        "ang_vel_z": (-1.0, 1.0),
      }
    ]
  return cfg
