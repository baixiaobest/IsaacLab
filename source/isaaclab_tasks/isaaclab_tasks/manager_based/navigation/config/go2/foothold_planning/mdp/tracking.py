"""Contact transitions shared by physics-step rewards and evaluation."""

from typing import NamedTuple

import torch


class Placement(NamedTuple):
    support: torch.Tensor
    reached: torch.Tensor
    lifted: torch.Tensor
    delta: torch.Tensor
    xy2: torch.Tensor
    scale: torch.Tensor


def track_placement(env, pos, was_stance, settled):
    """Latch each standing foot once per command, even if already planted.

    Horizontal distance determines acceptance. A foot is free to lift and
    correct its position before placement. Later lifts leave the latch set.
    """
    c = env.cmd
    stance = env.contact.stance
    delta = pos - c.target
    xy2 = delta[:, :, :2].square().sum(-1)
    scale = c.tol.square()
    support = c.stationary & stance
    lifted = c.stationary & c.placed & was_stance & ~stance
    reached = support & settled & ~c.placed & (xy2 <= scale)
    c.placed |= reached
    return Placement(support, reached, lifted, delta, xy2, scale)


class GaitSample(NamedTuple):
    settled: torch.Tensor
    support: torch.Tensor
    height: torch.Tensor
    vz2: torch.Tensor
    lift: torch.Tensor
    waiting_lifts: torch.Tensor
    scored: torch.Tensor
    ratio: torch.Tensor


def track_gait(env, was_stance, attempt, velocity, settled):
    """Sample after contact confirmation, before a hit can release the next target."""
    c = env.cmd
    d = env.robot.data
    stance = env.contact.stance
    lift = was_stance & ~stance & settled
    waiting = c.waiting & ~c.stationary & (c.index < env.cfg.length)
    waiting_lifts = (lift & waiting).sum(1)

    # Count from liftoff toward an active target up to, but excluding, landing.
    # Waiting on the ground cannot lengthen a swing. Goal age survives misses.
    moving = ~stance & ((c.swing_ticks > 0) | (lift & c.active))
    speed = velocity.norm(dim=-1) * moving
    c.swing_ticks += moving
    c.swing_speed_sum += speed
    c.swing_peak = torch.maximum(c.swing_peak, speed)
    c.goal_ticks += 1
    scored = attempt & (c.swing_ticks > 0)
    ratio = c.swing_ticks * c.frequency / (1.0 / env.physics_dt)
    return GaitSample(
        settled, stance.sum(1), d.root_pos_w[:, 2], d.root_lin_vel_w[:, 2].square(),
        lift, waiting_lifts, scored, ratio,
    )


def clear_landed_swings(cmd, stance):
    """Clear completed swings only after metrics have read their duration and speed."""
    for state in (cmd.swing_ticks, cmd.swing_speed_sum, cmd.swing_peak):
        state.masked_fill_(stance, 0)
