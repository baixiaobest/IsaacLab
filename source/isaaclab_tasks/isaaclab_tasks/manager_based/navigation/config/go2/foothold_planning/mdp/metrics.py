"""Physics integrals and statistics for completed rows only."""

import json
from pathlib import Path
import torch
from ..foothold_generator import LEGS


class Metrics:
    def __init__(self, env):
        n = env.num_envs
        self.values = {
            k: torch.zeros(n, device=env.device)
            for k in ("xy", "z", "error", "fixed", "slip", "energy", "spread", "travel", "sse")
        }
        self.cycles = torch.zeros_like(env.cmd.index)
        self.stance = torch.zeros_like(env.cmd.stall)
        # Each counted touchdown requires a confirmed liftoff and landing.
        size = env.max_episode_length * env.cfg.decimation // (2 * env.cfg.confirmation) + 1
        self.errors = torch.zeros(n, 4, size, device=env.device)

    def sample(self, env, attempt, xy, z, error, slip, power):
        v = self.values
        for key, x in (("xy", xy), ("z", z), ("error", error), ("fixed", xy <= 0.05)):
            v[key] += (attempt * x).sum(1)
        self.errors.scatter_add_(2, self.cycles.unsqueeze(-1), (attempt * error).unsqueeze(-1))
        self.cycles += attempt
        self.stance += env.contact.stance * env.physics_dt
        v["slip"] += slip * env.physics_dt
        v["energy"] += power * env.physics_dt

    def step(self, env, speed):
        c = env.cmd
        v = self.values
        v["spread"] = torch.maximum(v["spread"], c.index.amax(1) - c.index.amin(1))
        v["travel"] += speed * env.step_dt
        v["sse"] += (c.mean[:, 0] - c.speed[:, 0]).square()

    def finish(self, env, ids):
        result = {}
        if not env.manual:
            result = self.summary(env, ids)
        for x in (*self.values.values(), self.stance, self.cycles, self.errors):
            x[ids] = 0
        return result

    def summary(self, env, ids):
        c = env.cmd
        s = env.schedule
        steps = c.steps[ids, 0]
        duration = steps * env.step_dt
        cycles = self.cycles[ids]
        attempts = cycles.sum(1)
        hits = c.index[ids]
        total = attempts.sum()
        v = {k: x[ids] for k, x in self.values.items()}
        result = {
            "Placement/attempts": attempts.float(),
            "Placement/no_attempt": (attempts == 0).float(),
            "Placement/completions": hits.sum(1).float(),
            "Placement/spread": v["spread"],
            "Motion/duration": duration,
            "Motion/speed": v["travel"] / duration,
            "Motion/command": c.speed[ids, 0],
            "Motion/rmse": (v["sse"] / steps).sqrt(),
            "Motion/distance": v["travel"],
            "Motion/slip": v["slip"],
            "Motion/energy": v["energy"],
        }
        for key, x in env.raw.items():
            result["Raw/" + key] = x[ids].float()
        for i, leg in enumerate(LEGS):
            result["Placement/" + leg] = hits[:, i].float()
            result["Stall/" + leg] = c.stall[ids, i]
            result["Duty/" + leg] = self.stance[ids, i] / duration
            result["Frequency/" + leg] = cycles[:, i] / duration
        if total.item():
            for key, x in (
                ("success", hits),
                ("miss", cycles - hits),
                ("fixed5", v["fixed"]),
                ("xy", v["xy"]),
                ("z", v["z"]),
                ("error", v["error"]),
            ):
                result["Placement/" + key] = x.sum() / total
            valid = torch.arange(self.errors.shape[-1], device=env.device) < cycles.unsqueeze(-1)
            result["Placement/p95"] = torch.quantile(self.errors[ids][valid], 0.95)
        else:
            for key in ("success", "miss", "fixed5"):
                result["Placement/" + key] = 0.0
        eligible = (steps == env.episode_length_buf[ids]) & (c.level[ids, 0] == s.level)
        old = s.level
        if not s.cfg.frozen and old < s.last:
            s.update(hits.amin(1)[eligible].tolist())
        stride, _, tol = s.parameters()
        result.update(
            {
                "Schedule/level": float(s.level),
                "Schedule/stride": stride,
                "Schedule/tolerance": tol,
                "Schedule/count": float(len(s.window)),
                "Schedule/ratio": sum(s.window) / max(1, len(s.window)),
            }
        )
        if old != s.level and env.cfg.log_dir:
            with (Path(env.cfg.log_dir) / "levels.jsonl").open("a") as f:
                print(json.dumps(dict(step=env.common_step_counter, level=s.level)), file=f)
        return result
