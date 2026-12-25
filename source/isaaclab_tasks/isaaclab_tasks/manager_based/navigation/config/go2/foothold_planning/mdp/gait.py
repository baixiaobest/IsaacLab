"""Physics-tick gait statistics. Only completed scored swings enter swing dynamics."""

import torch


class Gait:
    def __init__(self, env):
        self.dt = env.physics_dt
        self.window = max(1, round(.1 / self.dt))
        self.slot = 0
        self.lift_age = torch.full_like(env.cmd.index, self.window)
        self.air_age = torch.full_like(env.cmd.index[:, 0], self.window)
        # Per-command-phase sums, with separate transition and steady standing bins.
        self.phases = torch.zeros(env.num_envs, 3, 9, device=env.device)
        self.totals = torch.zeros(env.num_envs, 17, device=env.device)
        self.peak = torch.zeros(env.num_envs, device=env.device)

    def reset(self, ids):
        self.phases[ids] = 0
        self.totals[ids] = 0
        self.peak[ids] = 0
        self.lift_age[ids] = self.window
        self.air_age[ids] = self.window

    def sample(self, env, sample, was_stance, hit):
        settled, support, height, vz2, lift, waiting_lifts, scored, ratio = sample
        c = env.cmd
        stance = env.contact.stance
        moving = settled & ~c.stationary
        stopping = c.segment_age < round(1 / env.step_dt)
        masks = torch.cat((moving, settled & c.stationary & stopping, settled & c.stationary & ~stopping), 1)
        horizontal = env.robot.data.root_lin_vel_w[:, :2].norm(dim=1)
        air = support == 0
        samples = torch.stack((settled[:, 0], air, support < 2, support == 4, height, height.square(),
                               vz2, horizontal, lift.sum(1)), 1)
        self.phases += masks[:, :, None] * samples[:, None, :]

        # A circular queue allows overlapping 100 ms windows. Only evaluate releases
        # that survived a full window without a reset or command change.
        self.lift_age.add_(1).masked_fill_(lift, 0)
        self.air_age.add_(1).masked_fill_(air, 0)
        due = c.release_history[:, self.slot]
        three = (self.lift_age < self.window).sum(1) >= 3

        fl, fr, rl, rr = stance.unbind(1)
        two = support == 2
        diagonal = two & ((fl & rr) | (fr & rl))
        lateral = two & ((fl & rl) | (fr & rr))
        landed = env.contact.stance & ~was_stance
        seconds = c.goal_ticks * self.dt
        self.totals += moving * torch.stack((
            two, diagonal, lateral, waiting_lifts, landed.sum(1), (landed & c.waiting).sum(1),
            scored.sum(1), (c.swing_ticks * scored).sum(1), (ratio * scored).sum(1),
            ((ratio < env.cfg.min_swing_ratio) & scored).sum(1), (c.swing_speed_sum * scored).sum(1),
            hit.sum(1), (seconds * hit).sum(1), (seconds * c.frequency * hit).sum(1),
            due, due & (self.air_age < self.window), due & three,
        ), 1)
        self.peak = torch.maximum(self.peak, (c.swing_peak * scored).amax(1))

    def release(self, cmd, released):
        cmd.goal_ticks.masked_fill_(released, 0)
        cmd.release_history[:, self.slot] = released.any(1)
        self.slot = (self.slot + 1) % self.window

    def snapshot(self, ids=slice(None)):
        result = {}
        for phase, prefix in enumerate(("", "transition_", "standing_")):
            count, air, low, four, z, z2, vz2, speed, lifts = self.phases[ids, phase].unbind(1)
            mean = z / count
            values = {
                "observed_s": count * self.dt,
                "airborne_ratio": air / count,
                "insufficient_support_ratio": low / count,
                "four_foot_support_ratio": four / count,
                "base_height_mean_m": mean,
                "base_height_std_m": (z2 / count - mean.square()).clamp_min(0).sqrt(),
                "vertical_velocity_rms_mps": (vz2 / count).sqrt(),
                "horizontal_speed_mps": speed / count,
                "physical_liftoffs": lifts.clone(),
            }
            result.update({prefix + key: value for key, value in values.items()})
        (two, diagonal, lateral, waiting, landings, taps, swings, ticks, ratios, short,
         speed_sum, hits, elapsed, normalized, releases, airborne, three) = self.totals[ids].unbind(1)
        result.update(
            diagonal_support_ratio=diagonal / two,
            lateral_support_ratio=lateral / two,
            waiting_liftoffs=waiting.clone(),
            waiting_touchdown_ratio=taps / landings,
            scored_swings=swings.clone(),
            scored_swing_mean_s=ticks * self.dt / swings,
            swing_ratio=ratios / swings,
            short_swing_rate=short / swings,
            swing_speed_mean_mps=speed_sum / ticks,
            swing_speed_peak_mps=self.peak[ids].where(swings > 0, torch.nan),
            goal_to_hit_mean_s=elapsed / hits,
            goal_to_hit_ratio=normalized / hits,
            release_events=releases.clone(),
            post_release_airborne_rate=airborne / releases,
            post_release_three_liftoff_rate=three / releases,
        )
        return result
