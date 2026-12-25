"""Physics integrals and statistics for completed rows only."""

from .curriculum import required_hits
from .gait import Gait
import torch
from ..foothold_generator import LEGS


class Metrics:
    def __init__(self, env):
        n = env.num_envs
        self.gait = Gait(env)
        self.values = {
            k: torch.zeros(n, device=env.device)
            for k in ("xy", "z", "error", "fixed", "slip", "energy", "spread", "travel", "sse")
        }
        for key in ("frequency", "stride", "command", "stationary", "liftoffs", "cadence_integral"):
            self.values[key] = torch.zeros(n, device=env.device)
        self.cycles = torch.zeros_like(env.cmd.index)
        self.stance = torch.zeros_like(env.cmd.stall)
        self.contacts = torch.zeros_like(self.cycles)
        self.phase_ticks = torch.zeros_like(self.cycles)
        self.phase_known = torch.zeros_like(self.cycles, dtype=torch.bool)
        for key in ("waiting", "taps", "swing", "swing_count", "support", "support_count"):
            self.values[key] = torch.zeros(n, device=env.device)
        # Each counted touchdown requires a confirmed liftoff and landing.
        size = env.max_episode_length * env.cfg.decimation // (2 * env.cfg.confirmation) + 1
        self.errors = torch.zeros(n, 4, size, device=env.device)

    def sample(self, env, attempt, xy, z, error, slip, power, was_stance):
        v = self.values
        settled = env.cmd.steps >= round(env.cfg.settling_time / env.step_dt)
        changed = (was_stance != env.contact.stance) & settled
        landed = changed & env.contact.stance
        self.contacts += landed
        waiting = env.cmd.waiting & settled & (env.cmd.index < env.cfg.length)
        v["waiting"] += waiting.sum(1) * env.physics_dt
        v["taps"] += (landed & waiting).sum(1)
        # Only average complete phases between two observed transitions.
        self.phase_ticks += 1
        for name, mask in (("swing", landed), ("support", changed & was_stance)):
            valid = mask & self.phase_known
            v[name] += (self.phase_ticks * valid).sum(1) * env.physics_dt
            v[name + "_count"] += valid.sum(1)
        self.phase_ticks.masked_fill_(changed, 0)
        self.phase_known |= changed
        for key, x in (("xy", xy), ("z", z), ("error", error), ("fixed", xy <= 0.05)):
            v[key] += (attempt * x).sum(1)
        self.errors.scatter_add_(2, self.cycles.unsqueeze(-1), (attempt * error).unsqueeze(-1))
        self.cycles += attempt
        self.stance += env.contact.stance * env.physics_dt
        v["slip"] += slip * env.physics_dt
        v["energy"] += power * env.physics_dt

    def track_spread(self, index):
        self.values["spread"] = torch.maximum(self.values["spread"], index.amax(1) - index.amin(1))

    def snapshot(self, env, ids=slice(None)):
        v = self.values
        seconds = (env.cmd.steps[ids] * env.step_dt - env.cfg.settling_time).clamp_min(0)
        hz = self.contacts[ids] / seconds.clamp_min(env.physics_dt)
        commanded = v["cadence_integral"][ids, None] / seconds.clamp_min(env.physics_dt)
        distance = v["travel"][ids]
        return {
            "physical_frequency_hz": hz.mean(1),
            "frequency_error_hz": (hz - commanded).abs().mean(1),
            "waiting_touchdowns": v["taps"][ids].clone(),
            "waiting_ratio": v["waiting"][ids] / (4 * seconds[:, 0]).clamp_min(env.physics_dt),
            "max_step_difference": v["spread"][ids].clone(),
            "swing_s": v["swing"][ids] / v["swing_count"][ids],
            "stance_s": v["support"][ids] / v["support_count"][ids],
            "energy_per_m": v["energy"][ids] / distance.where(distance > 0.001, torch.nan),
            "slip_m": v["slip"][ids].clone(),
        }

    def step(self, env, speed):
        c = env.cmd
        v = self.values
        v["frequency"] += c.frequency[:, 0]
        v["stride"] += c.stride[:, 0]
        v["command"] += c.speed[:, 0]
        v["stationary"] += c.stationary[:, 0]
        v["liftoffs"] += env.events["liftoff"]
        v["cadence_integral"] += c.frequency[:, 0] * env.step_dt * (c.steps[:, 0] > round(env.cfg.settling_time / env.step_dt))
        v["travel"] += speed * env.step_dt
        v["sse"] += (c.mean[:, 0] - c.speed[:, 0]).square()

    def finish(self, env, ids):
        result = {}
        if not env.manual:
            gait = self.gait.snapshot(ids)
            if getattr(env, "record", False):
                # Capture the first episode only, even if a stalled row resets many times.
                take = ~env.captured[ids]
                for name, values in {**self.snapshot(env, ids), **gait}.items():
                    target = env.last_gait[name]
                    target[ids] = torch.where(take, values, target[ids])
                env.captured[ids] = True
            else:
                result = self.summary(env, ids)
                # Filter undefined ratios in one transfer, avoiding a GPU sync for each metric.
                averages = torch.stack(list(gait.values())).nanmean(dim=1)
                valid = torch.isfinite(averages).tolist()
                for key, value, defined in zip(gait, averages, valid):
                    if defined:
                        prefix = "Stationary/" if key.startswith(("transition_", "standing_")) else "Gait/"
                        result[prefix + key] = value
        self.gait.reset(ids)
        for x in (*self.values.values(), self.stance, self.cycles, self.errors, self.contacts, self.phase_ticks, self.phase_known):
            x[ids] = 0
        return result

    def summary(self, env, ids):
        c = env.cmd
        s = env.schedule
        steps = c.steps[ids, 0]
        duration = steps * env.step_dt
        cycles = self.cycles[ids]
        attempts = cycles.sum(1)
        hits = c.prior_hits[ids] + c.index[ids]
        total = attempts.sum()
        v = {k: x[ids] for k, x in self.values.items()}
        result = {
            "Placement/attempts": attempts.float(),
            "Placement/no_attempt": (attempts == 0).float(),
            "Placement/completions": hits.sum(1).float(),
            "Placement/spread": v["spread"],
            "Motion/duration": duration,
            "Motion/speed": v["travel"] / duration,
            "Motion/command": v["command"] / steps,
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
        expected = c.expected[ids]
        required = required_hits(expected, s.cfg.promotion_hit_ratio)
        minimum = hits.amin(1, keepdim=True)
        passed = (expected > 0) & (minimum >= required)
        progressing = ~s.completed[ids] & (expected > 0)
        s.update(ids, passed)
        result.update({
            "Curriculum/mean_level": s.level.float().mean(),
            "Curriculum/completed_ratio": s.completed.float().mean(),
            "Curriculum/expected_hits": expected.flatten(),
            "Curriculum/required_hits": required.flatten().float(),
            "Command/frequency_hz": v["frequency"] / steps,
            "Command/stride_m": v["stride"] / steps,
            "Command/speed_mps": v["command"] / steps,
            "Command/stationary_fraction": v["stationary"] / steps,
            "Stationary/liftoffs": v["liftoffs"],
        })
        moving = expected > 0
        if moving.any():
            result["Curriculum/min_hit_ratio"] = minimum[moving] / expected[moving]
        if not s.cfg.frozen and progressing.any():
            result["Curriculum/promotion_rate"] = passed[progressing].float().mean()
        for level in range(s.last + 1):
            result[f"Curriculum/level_{level}"] = (s.level == level).float().mean()
        for key, value in self.snapshot(env, ids).items():
            if key not in ("energy_per_m", "swing_s", "stance_s", "slip_m"):
                result[f"Gait/{key}"] = value
        return result
