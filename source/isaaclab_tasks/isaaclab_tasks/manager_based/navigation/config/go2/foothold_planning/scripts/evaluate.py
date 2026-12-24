"""Paired deterministic first-episode trials. Preserve missing and failed attempts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Foothold-Planning-Unitree-Go2-Play-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", type=Path, default=Path("logs/foothold_eval"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import gymnasium as gym
import torch
import isaaclab_tasks
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
cfg.seed = args.seed
cfg.schedule.frozen = cfg.schedule.fixed_evaluation = True
cfg.markers = False
agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
from importlib.metadata import version
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
vec = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
env = vec.unwrapped
runner = OnPolicyRunner(vec, agent.to_dict(), log_dir=None, device=env.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.device)
env.record = True


@torch.inference_mode()
def trial(name, seed):
    torch.manual_seed(seed)
    vec.reset()
    c = env.cmd
    n = env.num_envs
    device = env.device
    shift = torch.zeros_like(c.sequence)
    if name == "left":
        shift[:, 0, 0, 1] = 0.05
    if name == "right":
        shift[:, 0, 3, 1] = -0.05
    if name == "noise":
        shift[..., :2].uniform_(-0.05, 0.05)
    c.sequence += shift
    c.target.copy_(c.sequence[:, 0])
    if name in ("slow", "fast"):
        c.speed.fill_(0.15 if name == "slow" else 0.4)
    command = c.speed[:, 0].clone()
    obs = vec.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    duration = torch.zeros(n, device=device)
    speed = duration.clone()
    falls = duration.clone()
    progress = torch.zeros_like(c.index)
    attempts = torch.zeros_like(c.index)
    first = torch.zeros_like(c.sequence)
    error = torch.zeros_like(c.sequence[..., 0])
    seen = torch.zeros_like(error, dtype=torch.bool)
    for step in range(env.max_episode_length):
        if step == 25 and name == "mid":
            # Shift the active FL target before onset, otherwise its successor.
            rows = c.rows[:, 0]
            active = c.index[:, 0].clamp_max(cfg.length - 1)
            pending = (~env.contact.stance[:, 0]) & (env.contact.count[:, 0] > 0)
            k = active + (pending | seen[rows, active, 0]).long()
            valid = alive & (k < cfg.length)
            shift[rows[valid], k[valid], 0, 1] = 0.05
            c.sequence[rows[valid], k[valid], 0, 1] += 0.05
            c.target[:, 0] = c.sequence[rows, active, 0]
            obs = vec.get_observations()
        action = policy(obs)
        if name == "standing":
            action.zero_()
        if name == "random":
            action.uniform_(-1, 1)
        obs, _, done, _ = vec.step(action)
        duration += alive * env.step_dt
        speed += alive * env.last_speed * env.step_dt
        falls += alive * env.raw["fall"]
        for attempt, hit, index, point, goal in env.trace:
            valid = attempt & alive[:, None]
            attempts += valid
            progress += hit & alive[:, None]
            loc = (c.rows, index.clamp_max(cfg.length - 1), c.legs)
            new = valid & ~seen[loc]
            first[loc] = torch.where(new[..., None], point, first[loc])
            error[loc] = torch.where(new, (point - goal)[..., :2].norm(dim=-1), error[loc])
            seen[loc] |= valid
        alive &= ~done.bool()
        if not alive.any():
            break
    return [
        x.cpu() for x in (first, seen, shift, error, attempts, progress, duration, speed / duration, falls, command)
    ]


def avg(values):
    return values.float().mean().item() if values.numel() else None


rows = []
for start in range(0, args.episodes, args.num_envs):
    seed = args.seed + start
    for name in ("nominal", "standing", "random", "left", "right", "noise", "mid", "slow", "fast"):
        result = trial(name, seed)
        if name == "nominal":
            reference = result
        for i in range(min(args.num_envs, args.episodes - start)):
            point, seen, shift, error, attempts, progress, duration, speed, fall, command = [v[i] for v in result]
            paired = seen & reference[1][i]
            changed = shift.norm(dim=-1) > 0
            if name == "noise":
                # Exclude the unused private tail from missing-attempt counts.
                indices = torch.arange(cfg.length)[:, None]
                changed &= (indices <= progress) | (indices <= reference[5][i])
            matched = paired & changed
            delta = (point - reference[0][i])[matched]
            request = shift[matched]
            gain = (delta * request).sum(-1) / request.square().sum(-1)
            row = dict(
                scenario=name,
                episode=start + i,
                seed=seed,
                slot=i,
                command=float(command),
                speed=float(speed),
                duration=float(duration),
                fall=int(fall),
                first_error=avg(error[seen]),
                changed_error=avg(error[seen & changed]),
                retries=int(attempts.sum() - seen.sum()),
                attempts=int(attempts.sum()),
                missing_legs=int((attempts == 0).sum()),
                matched=int(matched.sum()),
                missing=int((changed & ~paired).sum()),
                gain=avg(gain),
                actual_y=avg(delta[:, 1]),
                requested_y=avg(shift[changed][:, 1]),
                paired_request_y=avg(request[:, 1]),
                other_displacement=avg((point - reference[0][i])[paired & ~changed][:, :2].norm(dim=-1)),
            )
            row.update(zip(("FL", "FR", "RL", "RR"), progress.tolist()))
            rows.append(row)
        print(name, rows[-1])
args.out.mkdir(parents=True, exist_ok=True)
with (args.out / "episodes.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
summary = {}
for name in sorted(set(r["scenario"] for r in rows)):
    group = [r for r in rows if r["scenario"] == name]
    summary[name] = {
        k: mean(vals) if (vals := [r[k] for r in group if r[k] is not None]) else None for k in list(rows[0])[4:]
    }
(args.out / "summary.json").write_text(
    json.dumps(
        dict(
            checkpoint=args.checkpoint,
            seed=args.seed,
            episodes=args.episodes,
            tolerance=0.05,
            level=env.schedule.level,
            results=summary,
        ),
        indent=2,
    )
)
vec.close()
app.close()
