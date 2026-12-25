"""Pure reward formulas and physics-step accumulation into unweighted buffers."""

from .tracking import GaitSample, Placement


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


def slip(velocity, stance):
    """Sum horizontal speeds of feet in confirmed contact."""
    return (velocity[..., :2].norm(dim=-1) * stance).sum(1)


def power(applied_torque, joint_velocity):
    """Absolute mechanical power summed over actuators, also logged at zero weight."""
    return (applied_torque * joint_velocity).abs().sum(1)


def torque(applied_torque):
    """Squared joint effort summed over actuators."""
    return applied_torque.square().sum(1)


def collision(forbidden_forces):
    """Count base, thigh and calf contacts exceeding 10 N."""
    return (forbidden_forces.norm(dim=-1) > 10).sum(1)


def hold(xy2, scale, support):
    """Average standing credit over all four feet, with zero for missing contacts.

    Horizontal error of one tolerance radius earns exp(-1) of full credit.
    """
    return ((-xy2 / scale).exp() * support).mean(1)


def insufficient_support(support, settled):
    """Charge 4 for flight, 1 for single support and 0 for any two or more contacts."""
    return (2 - support).clamp_min(0).square() * settled


def vertical_velocity(vz2, settled):
    """Penalize both rising and falling using the squared speed shared with gait metrics."""
    return vz2 * settled


def base_height(height, target_height, settled):
    """Squared deviation from nominal flat-plane base height."""
    return (height - target_height).square() * settled


def fall(env):
    return env.reasons["fall"].float() / env.step_dt


def accuracy(hit, error, tolerance):
    """Per-foot moving bonus using the 3D error at contact onset, only on hits."""
    return hit * (-(error / tolerance).square()).exp()


def stationary_accuracy(placement: Placement):
    """One-time 3D accuracy credit for each newly placed standing foot."""
    return ((-placement.delta.square().sum(-1) / placement.scale).exp() * placement.reached).sum(1)


def short_swing(ratio, scored, minimum):
    """Penalize squared fractional shortfall on each scored landing, hit or miss.

    At 2.5 Hz a minimum of 0.30 periods means 120 ms. A 60 ms swing costs
    0.25 before weighting. Longer swings earn no bonus beyond the minimum.
    """
    shortfall = (1 - ratio / minimum).clamp_min(0)
    return (shortfall.square() * scored).sum(1)


def accumulate_standing(env, placement: Placement):
    """Hold pays continuously. Each liftoff after placement costs one event."""
    env.rates["hold"] += hold(placement.xy2, placement.scale, placement.support)
    env.events["liftoff"] += placement.lifted.sum(1)
    env.events["completion"] += placement.reached.sum(1)
    env.events["accuracy"] += stationary_accuracy(placement)


def accumulate_gait(env, sample: GaitSample):
    """Shared body costs start after settling. Only moving feet incur the two event costs."""
    settled = sample.settled[:, 0]
    env.rates["insufficient_support"] += insufficient_support(sample.support, settled)
    env.rates["vertical_velocity"] += vertical_velocity(sample.vz2, settled)
    env.rates["base_height"] += base_height(sample.height, env.cfg.target_height, settled)
    env.events["waiting_liftoff"] += sample.waiting_lifts
    env.events["short_swing"] += short_swing(sample.ratio, sample.scored, env.cfg.min_swing_ratio)


def accumulate_contact(env, attempt, hit, bonus, velocity, force):
    """Score moving touchdowns and physical costs. Reuse slip and power for evaluation."""
    env.events["completion"] += hit.sum(1)
    env.events["accuracy"] += bonus.sum(1)
    env.events["miss"] += (attempt & ~hit).sum(1)

    data = env.robot.data
    sliding = slip(velocity, env.contact.stance)
    watts = power(data.applied_torque, data.joint_vel)
    env.rates["power"] += watts
    env.rates["slip"] += sliding
    env.rates["torque"] += torque(data.applied_torque)
    env.rates["collision"] += collision(force[:, env.forbidden])
    return sliding, watts
