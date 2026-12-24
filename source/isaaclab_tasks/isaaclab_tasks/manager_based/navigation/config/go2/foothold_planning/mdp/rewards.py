def event(env, key):
    return env.events[key] / env.step_dt


def rate(env, key):
    return env.rates[key] / env.cfg.decimation


def speed(env):
    return (-((env.cmd.mean - env.cmd.speed) / 0.3).square()).exp().flatten()


def fall(env):
    return env.reasons["fall"].float() / env.step_dt
