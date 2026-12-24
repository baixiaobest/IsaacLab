def reason(env, key):
    return env.reasons[key]


def classify(env):
    c = env.cmd
    active = c.index < env.cfg.length
    distance = (c.target[:, :, :2] - env.robot.data.root_pos_w[:, None, :2]).norm(dim=-1)
    fall = (env.base_count >= 2) | (env.robot.data.projected_gravity_b[:, 2] > -0.5) | env.fallen
    stall = (active & (c.stall >= env.cfg.stall_timeout)).any(1)
    far = (active & (distance > env.cfg.max_distance)).any(1)
    done = ~active.any(1)
    timeout = env.episode_length_buf + 1 >= env.max_episode_length
    env.raw = dict(fall=fall, stall=stall, far=far, success=done, timeout=timeout)
    env.reasons = {}
    prior = False
    for key, value in env.raw.items():
        env.reasons[key] = value & ~prior if key != "fall" else value
        prior = prior | value
