def event(env, key):
    return env.events[key] / env.step_dt


def rate(env, key):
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
    """Credit an already planted foot once and integrate support at every physics tick."""
    c = env.cmd
    stance = env.contact.stance
    delta = pos - c.target
    xy2 = delta[:, :, :2].square().sum(-1)
    scale = c.tol.square()
    support = c.stationary & stance
    env.rates["hold"] += ((-xy2 / scale).exp() * support).mean(1)
    env.events["liftoff"] += (c.stationary & c.placed & was_stance & ~stance).sum(1)
    settled = c.steps >= round(env.cfg.settling_time / env.step_dt)
    reached = support & settled & ~c.placed & (xy2 <= scale)
    env.events["completion"] += reached.sum(1)
    env.events["accuracy"] += ((-delta.square().sum(-1) / scale).exp() * reached).sum(1)
    c.placed |= reached


def fall(env):
    return env.reasons["fall"].float() / env.step_dt
