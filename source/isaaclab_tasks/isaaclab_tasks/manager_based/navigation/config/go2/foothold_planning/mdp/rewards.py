import torch


def event(env, key):
    """Cancel the reward manager dt multiplier so each event receives its full configured weight."""
    return env.events[key] / env.step_dt


def rate(env, key):
    """Average physics samples before the reward manager integrates the rate over one policy step."""
    return env.rates[key] / env.cfg.decimation


def speed(env):
    tracking = (-((env.cmd.mean - env.cmd.speed) / 0.3).square()).exp()
    return (tracking * ~env.cmd.stationary).flatten()


def still(env):
    velocity = env.robot.data.root_lin_vel_w[:, :2]
    return (-(velocity / 0.1).square().sum(1)).exp() * env.cmd.stationary[:, 0]


def stable(env):
    omega = env.robot.data.root_ang_vel_b
    return (-(omega / 0.3).square().sum(1)).exp() * env.cmd.stationary[:, 0]


def stationary_contact(env, pos, was_stance):
    """Reward planting and keeping each foot near its fixed standing target.

    FootholdEnvCfg weights the raw terms. Hold earns continuous credit per second.
    Completion and accuracy pay once per foot per stationary command. Each later
    liftoff costs one event, even if the same foot subsequently lands on target.
    Standing never advances the moving goal index. Body stillness and angular
    stability are separate rewards in still() and stable().
    """
    c = env.cmd
    stance = env.contact.stance
    delta = pos - c.target
    xy2 = delta[:, :, :2].square().sum(-1)
    scale = c.tol.square()
    support = c.stationary & stance
    # Average over all four feet so a missing contact earns zero for its share.
    # Horizontal error of one tolerance radius earns exp(-1) of full hold credit.
    env.rates["hold"] += ((-xy2 / scale).exp() * support).mean(1)

    # Charge only the confirmed stance-to-air transition after initial placement.
    # Leave an unplaced foot free to lift and correct its position.
    env.events["liftoff"] += (c.stationary & c.placed & was_stance & ~stance).sum(1)

    # An already planted foot can qualify without lifting. XY decides acceptance,
    # while 3D distance determines the one-time accuracy bonus. The placed latch
    # survives subsequent liftoffs until the next command or episode reset.
    settled = c.steps >= round(env.cfg.settling_time / env.step_dt)
    reached = support & settled & ~c.placed & (xy2 <= scale)
    env.events["completion"] += reached.sum(1)
    env.events["accuracy"] += ((-delta.square().sum(-1) / scale).exp() * reached).sum(1)
    c.placed |= reached


def fall(env):
    return env.reasons["fall"].float() / env.step_dt


def gait_costs(env, was_stance, attempt, hit, velocity):
    """Discourage jumping, crouching, tapping and rushed swings after settling.

    Accumulate positive costs here. FootholdEnvCfg supplies negative weights.
    The reward manager integrates rates over time and charges events once.
    Run after contact confirmation and before advance() so each transition is
    attributed to the target and waiting state that existed when it occurred.
    """
    c, cfg = env.cmd, env.cfg
    d = env.robot.data
    settled = c.steps >= round(cfg.settling_time / env.step_dt)
    stance = env.contact.stance
    support = stance.sum(1)
    height = d.root_pos_w[:, 2]
    vz2 = d.root_lin_vel_w[:, 2].square()

    # Shared moving and standing costs. Two or more contacts are free regardless
    # of leg pairing. One supporting foot costs 1 and flight costs 4 before weighting.
    # Penalize both rising and falling, and deviations from nominal flat-plane height.
    env.rates["insufficient_support"] += (2 - support).clamp_min(0).square() * settled[:, 0]
    env.rates["vertical_velocity"] += vz2 * settled[:, 0]
    env.rates["base_height"] += (height - cfg.target_height).square() * settled[:, 0]

    # A moving foot that has scored should stay planted until its next goal.
    # Penalize each extra liftoff once. stationary_contact handles standing instead.
    lift = was_stance & ~stance & settled
    waiting = c.waiting & ~c.stationary & (c.index < cfg.length)
    waiting_lifts = (lift & waiting).sum(1)
    env.events["waiting_liftoff"] += waiting_lifts

    # Start the timer only on liftoff toward an active moving target. Time spent
    # waiting on the ground cannot lengthen a swing. Integrate speed for diagnostics
    # from confirmed liftoff up to, but excluding, the confirmed landing tick.
    moving = ~stance & ((c.swing_ticks > 0) | (lift & c.active))
    speed = velocity.norm(dim=-1) * moving
    c.swing_ticks += moving
    c.swing_speed_sum += speed
    c.swing_peak = torch.maximum(c.swing_peak, speed)

    # Each scored landing (hit or miss) pays the squared fractional shortfall.
    # At 2.5 Hz the default 0.30 period minimum is 120 ms. A 60 ms swing costs
    # 0.25 before weighting. Longer swings earn no bonus beyond the minimum.
    scored = attempt & (c.swing_ticks > 0)
    ratio = c.swing_ticks * c.frequency / (1.0 / env.physics_dt)
    shortfall = (1 - ratio / cfg.min_swing_ratio).clamp_min(0)
    env.events["short_swing"] += (shortfall.square() * scored).sum(1)

    # Read completed swing data before clearing it. Goal age is independent of
    # swing age and continues through misses until the next target is released.
    c.goal_ticks += 1
    env.metrics.gait.sample(env, settled, support, height, vz2, lift, was_stance, waiting_lifts, scored, ratio, hit)
    for state in (c.swing_ticks, c.swing_speed_sum, c.swing_peak):
        state.masked_fill_(stance, 0)
