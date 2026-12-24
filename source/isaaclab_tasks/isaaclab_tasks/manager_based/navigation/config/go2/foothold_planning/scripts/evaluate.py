"""Evaluate a fixed grid of Go2 foothold commands using deterministic policy inference."""

import argparse
import csv
import hashlib
import json
import math
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean, median
from time import monotonic

from isaaclab.app import AppLauncher

LEGACY_VERSION = "foothold-command-grid-v2"
SPEEDS = (0.25, 0.50, 1.00)
STRIDES = (0.10, 0.15, 0.20)
DIRECTIONS = (0, -45, 45, -90, 90, -135, 135, 180)
TERMINATIONS = ("fall", "stall", "far", "success", "timeout")
REQUIRED_HITS = 5

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Foothold-Planning-Unitree-Go2-Play-v0")
parser.add_argument("--protocol", choices=("frequency", "legacy"), default="frequency")
parser.add_argument("--smoke", action="store_true", help="Evaluate only two forward scenarios.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episodes", type=int, default=100, help="Seeded reset cases per scenario.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", type=Path, default=Path("logs/foothold_eval"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.episodes < 1 or args.num_envs < 1:
    parser.error("--episodes and --num_envs must be positive.")
legacy = args.protocol == "legacy"
PROTOCOL_VERSION = LEGACY_VERSION if legacy else "foothold-frequency-grid-v3"
app = AppLauncher(args).app

import gymnasium as gym
import torch

import isaaclab_tasks
from isaaclab.utils.math import quat_mul
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.manager_based.navigation.config.go2.foothold_planning.foothold_generator import LEGS, yaw
from isaaclab_tasks.manager_based.navigation.config.go2.foothold_planning.mdp.curriculum import hit_targets
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner


def make_manifest(env):
    # Sample on CPU once in case order, independently of simulator batching.
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    yaw_offsets_deg = (torch.rand(args.episodes, generator=generator) * 30 - 15).tolist()
    scenarios = {}
    if legacy:
        for direction, stride, speed in product(DIRECTIONS, STRIDES, SPEEDS):
            name = f"yaw_{direction:+d}_stride_{stride:.2f}_speed_{speed:.3f}"
            scenarios[name] = dict(direction_deg=direction, stride_m=stride, command_speed_mps=speed)
        criteria = dict(required_hits_per_leg=REQUIRED_HITS)
    else:
        ratio = env.cfg.schedule.promotion_hit_ratio
        criteria = dict(promotion_hit_ratio=ratio, max_step_difference=env.cfg.max_step_difference,
                        scheduled_advancement=True, settling_time_s=env.cfg.settling_time)
        for direction, stride, hz in product(DIRECTIONS, (*STRIDES, 0.25), (1.5, 2.5, 3., 4.)):
            expected, required = hit_targets(torch.tensor(hz), env.cfg.episode_length_s, ratio)
            name = f"yaw_{direction:+d}_stride_{stride:.2f}_hz_{hz:.1f}"
            scenarios[name] = dict(direction_deg=direction, stride_m=stride, command_speed_mps=stride * hz,
                                   frequency_hz=hz, expected_hits_per_leg=float(expected),
                                   required_hits_per_leg=int(required))
    if args.smoke:
        forward = [key for key, value in scenarios.items() if value["direction_deg"] == 0]
        scenarios = {key: scenarios[key] for key in (forward[0], forward[-1])}
    return dict(
        protocol_version=PROTOCOL_VERSION,
        task=args.task,
        seed=args.seed,
        num_envs=env.num_envs,
        tolerance=env.cfg.schedule.tolerance_by_level[-1],
        policy_dt_s=env.step_dt,
        physics_dt_s=env.physics_dt,
        max_steps=env.max_episode_length,
        targets_per_leg=env.cfg.length,
        offsets=env.cfg.offsets,
        stall_timeout_s=env.cfg.stall_timeout,
        max_target_distance_m=env.cfg.max_distance,
        **criteria,
        scenarios=scenarios,
        cases=[dict(case_id=i, reset_yaw_offset_deg=offset) for i, offset in enumerate(yaw_offsets_deg)],
    )


@torch.inference_mode()
def run_batch(vec, policy, scenario, cases, base_quat):
    env = vec.unwrapped
    cmd = env.cmd
    cmd.evaluation_command = (
        scenario["stride_m"], scenario["command_speed_mps"], math.radians(scenario["direction_deg"])
    )
    n = env.num_envs
    device = env.device
    offsets_deg = [case["reset_yaw_offset_deg"] for case in cases]
    offsets_deg += [offsets_deg[-1]] * (n - len(cases))
    half_angle = torch.tensor(offsets_deg, device=device).deg2rad() / 2
    orientation = torch.zeros_like(base_quat)
    orientation[:, 0] = half_angle.cos()
    orientation[:, 3] = half_angle.sin()
    env.robot.data.default_root_state[:, 3:7] = quat_mul(orientation, base_quat)
    obs, _ = vec.reset()
    direction = cmd.direction.clone()
    initial_yaw = yaw(env.robot.data.default_root_state[:, 3:7])
    alive = torch.arange(n, device=device) < len(cases)
    steps = torch.zeros(n, dtype=torch.long, device=device)
    completion_step = torch.zeros_like(steps)
    terminal = torch.full_like(steps, -1)
    hits = torch.zeros_like(cmd.index)
    attempts = torch.zeros_like(hits)
    seen = torch.zeros_like(cmd.sequence[..., 0], dtype=torch.bool)
    first_hit = torch.zeros_like(seen)
    first_error = torch.zeros_like(seen, dtype=cmd.target.dtype)
    gait = {} if legacy else {key: torch.zeros(n, device=device) for key in env.metrics.snapshot(env)}
    required = scenario.get("required_hits_per_leg", REQUIRED_HITS)
    motion = torch.zeros(n, 5, device=device)

    for step in range(1, env.max_episode_length + 1):
        obs, _, done, _ = vec.step(policy(obs))
        along = (env.last_velocity * direction).sum(dim=1)
        lateral = direction[:, 0] * env.last_velocity[:, 1] - direction[:, 1] * env.last_velocity[:, 0]
        yaw_delta = env.last_yaw - initial_yaw
        yaw_error = torch.atan2(yaw_delta.sin(), yaw_delta.cos()).abs()
        motion += alive[:, None] * torch.stack(
            (along, (along - scenario["command_speed_mps"]).abs(), lateral.abs(), yaw_error, lateral), dim=1
        )
        steps += alive
        for attempt, hit, index, point, goal in env.trace:
            valid = attempt & alive[:, None]
            attempts += valid
            hits += hit & alive[:, None]
            loc = (cmd.rows, index.clamp_max(env.cfg.length - 1), cmd.legs)
            first = valid & ~seen[loc]
            first_hit[loc] |= first & hit
            first_error[loc] = torch.where(first, (point - goal)[..., :2].norm(dim=-1), first_error[loc])
            seen[loc] |= valid
        newly_complete = alive & (completion_step == 0) & (hits >= required).all(dim=1)
        completion_step = torch.where(newly_complete, step, completion_step)
        finished = alive & done.bool()
        for key in gait:
            gait[key] = torch.where(finished, env.last_gait[key], gait[key])
        for code, reason in enumerate(TERMINATIONS):
            terminal = torch.where(finished & env.reasons[reason], code, terminal)
        alive &= ~finished
        if not alive.any():
            break

    if (terminal[:len(cases)] < 0).any():
        raise RuntimeError("An evaluation episode ended without a recorded termination reason.")
    measured = (
        steps, completion_step, terminal, hits, attempts, seen, first_hit, first_error,
        motion[:, :4] / steps.clamp_min(1)[:, None], motion[:, 4] * env.step_dt,
    )
    measurements = [value.cpu() for value in measured]
    gait = {key: value.tolist() for key, value in gait.items()}
    for i, (case, values) in enumerate(zip(cases, zip(*measurements))):
        duration, complete, reason, progress, tries, attempted, first_success, errors, speeds, drift = values
        error_samples = errors[attempted].tolist()
        along, speed_mae, lateral_mae, yaw_mae = speeds.tolist()
        extra = {k: v[i] if math.isfinite(v[i]) else None for k, v in gait.items()}
        if not legacy:
            extra["min_hit_ratio"] = int(progress.min()) / scenario["expected_hits_per_leg"]
            if int(duration) * env.step_dt <= env.cfg.settling_time:
                for key in ("physical_frequency_hz", "frequency_error_hz", "waiting_ratio"):
                    extra[key] = None
        yield dict(
            **extra,
            **case, **scenario,
            duration_s=int(duration) * env.step_dt,
            termination=TERMINATIONS[int(reason)],
            completed=int(complete > 0),
            time_to_completion_s=int(complete) * env.step_dt if complete else None,
            attempts=int(tries.sum()),
            first_attempts=len(error_samples),
            first_attempt_hits=int(first_success.sum()),
            first_xy_error_m=mean(error_samples) if error_samples else None,
            retries=int(tries.sum()) - len(error_samples),
            missing_legs=int((tries == 0).sum()),
            min_leg_hits=int(progress.min()),
            **dict(zip(LEGS, progress.tolist())),
            achieved_speed_mps=along,
            speed_mae_mps=speed_mae,
            lateral_speed_mae_mps=lateral_mae,
            cross_track_drift_m=float(drift),
            yaw_drift_mae_deg=math.degrees(yaw_mae),
        ), error_samples


def summarize(scenario, rows, errors):
    episodes = len(rows)
    completed = [r for r in rows if r["completed"]]
    attempted = sum(r["first_attempts"] for r in rows)
    result = dict(
        **scenario,
        episodes=episodes,
        completion_rate=len(completed) / episodes,
        fall_free_completion_rate=sum(r["termination"] != "fall" for r in completed) / episodes,
        time_to_completion_s=mean(r["time_to_completion_s"] for r in completed) if completed else None,
        first_attempt_hit_rate=sum(r["first_attempt_hits"] for r in rows) / attempted if attempted else None,
        first_attempts=attempted,
        first_error_median_m=median(errors) if errors else None,
        first_error_p90_m=sorted(errors)[math.ceil(0.9 * len(errors)) - 1] if errors else None,
    )
    for key in (*LEGS, "min_leg_hits", "retries", "missing_legs", "duration_s", "achieved_speed_mps",
                "speed_mae_mps", "lateral_speed_mae_mps", "yaw_drift_mae_deg"):
        result[key] = mean(r[key] for r in rows)
    if not legacy:
        for key in ("physical_frequency_hz", "frequency_error_hz", "waiting_ratio", "waiting_touchdowns",
                    "min_hit_ratio", "stance_s", "swing_s", "energy_per_m", "slip_m"):
            samples = [r[key] for r in rows if r[key] is not None]
            result[key] = mean(samples) if samples else None
        result["max_step_difference"] = max(r["max_step_difference"] for r in rows)
        result["first_error_mean_m"] = mean(errors) if errors else None
        result["first_error_p95_m"] = sorted(errors)[math.ceil(.95 * len(errors)) - 1] if errors else None
    result["mean_abs_cross_track_drift_m"] = mean(abs(r["cross_track_drift_m"]) for r in rows)
    for reason in TERMINATIONS:
        count = sum(r["termination"] == reason for r in rows)
        result[f"{reason}_count"] = count
        result[f"{reason}_rate"] = count / episodes
    return result


def print_progress(completed, total, started_at, scenario_index, scenario_count, name=None):
    elapsed = monotonic() - started_at
    eta = f"{elapsed * (total - completed) / completed:.1f}s" if completed else "n/a"
    status = "writing_artifacts" if name is None else "running"
    stage = "finalizing" if name is None else f"seed {args.seed} (1/1)"
    scenario = "" if name is None else f", scenario {scenario_index}/{scenario_count} {name}"
    print(
        f"[EVAL] {status}: {completed}/{total} episodes ({100 * completed / total:.1f}%), "
        f"{stage}, elapsed {elapsed:.1f}s, ETA {eta}{scenario}",
        flush=True,
    )


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    # Keep the paired protocol independent of interactive Play experiments.
    cfg.scheduled_advancement = not legacy
    cfg.max_step_difference = None if legacy else 1
    cfg.length = 64 if legacy else 80
    cfg.seed = args.seed
    cfg.schedule.level = 7
    cfg.schedule.frozen = cfg.schedule.fixed_evaluation = True
    # Keep startup resets fixed before run_batch installs the scenario command.
    cfg.travel_direction_range_deg = (0.0, 0.0)
    cfg.frequency_range_hz = cfg.stride_range_m = None
    cfg.markers = False
    agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    vec = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    try:
        env = vec.unwrapped
        runner = OnPolicyRunner(vec, agent.to_dict(), log_dir=None, device=env.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.device)
        env.record = True
        base_quat = env.robot.data.default_root_state[:, 3:7].clone()
        manifest = make_manifest(env)
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "case_manifest.json").write_bytes(manifest_bytes)
        results = {}
        started_at = monotonic()
        scenario_count = len(manifest["scenarios"])
        total = args.episodes * scenario_count
        completed = 0
        with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as output:
            writer = None
            for index, (name, scenario) in enumerate(manifest["scenarios"].items(), start=1):
                rows, errors = [], []
                print_progress(completed, total, started_at, index, scenario_count, name)
                for start in range(0, args.episodes, env.num_envs):
                    cases = manifest["cases"][start : start + env.num_envs]
                    for row, samples in run_batch(vec, policy, scenario, cases, base_quat):
                        row = dict(scenario=name, **row)
                        if writer is None:
                            writer = csv.DictWriter(output, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                        errors.extend(samples)
                    completed += len(cases)
                    print_progress(completed, total, started_at, index, scenario_count, name)
                results[name] = summarize(scenario, rows, errors)
                print(f"{name}: {results[name]}", flush=True)
        print_progress(completed, total, started_at, scenario_count, scenario_count)
        summary = dict(
            protocol_version=PROTOCOL_VERSION,
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            checkpoint=args.checkpoint,
            seed=args.seed,
            episodes=args.episodes,
            level=cfg.schedule.level,
            tolerance=manifest["tolerance"],
            results=results,
        )
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    finally:
        vec.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
