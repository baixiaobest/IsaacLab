from types import SimpleNamespace

import torch

from foothold_planning.mdp import rewards, tracking
from foothold_planning.mdp.commands import Commands, switch_commands
from foothold_planning.mdp.curriculum import Curriculum, Schedule, required_hits
from foothold_planning.mdp.touchdown import Contacts


def make_env(n=4, probability=.10):
    cfg = SimpleNamespace(
        length=4, offsets=((.1, .1, 0.),) * 4, travel_direction_range_deg=(-180., 180.),
        frequency_range_hz=(2.5, 2.5), stride_range_m=(.2, .2), scheduled_advancement=True,
        max_step_difference=1, episode_length_s=20., command_resampling_time_s=10.,
        stationary_probability=probability, settling_time=.5,
    )
    root = torch.zeros(n, 13)
    root[:, 3] = 1
    data = SimpleNamespace(root_state_w=root, root_lin_vel_w=root[:, 7:10], root_ang_vel_b=root[:, 10:])
    env = SimpleNamespace(cfg=cfg, num_envs=n, device="cpu", physics_dt=.005, step_dt=.02,
                          contact=Contacts(n, "cpu"), marker_kind=torch.zeros(n, 4),
                          robot=SimpleNamespace(data=data), schedule=Curriculum(Schedule(), n, "cpu"),
                          events={key: torch.zeros(n) for key in ("completion", "accuracy", "liftoff")},
                          rates={"hold": torch.zeros(n)})
    env.cmd = Commands(env)
    env.cmd.reset(torch.arange(n), root, env.schedule)
    return env


def test_sampling_and_full_horizon_budget():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        c = make_env(4096).cmd
    stopped = c.plan[:, :, 1] == 0
    assert .08 < stopped.float().mean() < .12
    assert torch.unique(stopped, dim=0).shape[0] == 4
    assert torch.equal(c.expected[:, 0], (~stopped).sum(1) * 25.)
    assert required_hits(c.expected, .7).unique().tolist() == [0, 18, 35]


def test_switch_all_transition_types_and_partial_reset():
    env = make_env(5)
    c = env.cmd
    root = env.robot.data.root_state_w
    ids = torch.arange(5)
    move, stop = [.2, 2.5, 0.], [0., 0., 0.]
    c.plan[:] = torch.tensor([[move, move], [move, stop], [stop, move], [stop, stop], [move, stop]])
    c.activate(ids, root, 0)
    c.index[:2] = 3
    c.steps[:] = c.segment_age[:] = 500
    c.steps[-1] = c.segment_age[-1] = 499
    c.history.fill_(1)
    env.contact.armed.fill_(True)
    root[:, 0] = 5
    switch_commands(env, None)
    assert c.stationary.flatten().tolist() == [False, True, False, True, False]
    assert c.prior_hits[:, 0].tolist() == [3, 3, 0, 0, 0]
    assert not c.index.any() and not c.history[:-1].any() and c.history[-1].all()
    assert c.steps[0] == 500 and c.segment_age[0] == 0
    assert not env.contact.armed[:-1].any() and env.contact.armed[-1].all()
    torch.testing.assert_close(c.target[:, 0, 0], torch.tensor([5.3, 5., 5.3, 5., .3]))
    c.reset([0], root[:1], env.schedule)
    assert c.prior_hits[0].sum() == 0 and c.prior_hits[1].sum() == 12


def test_stationary_placement_and_liftoff_are_one_shot():
    env = make_env(probability=1.)
    c = env.cmd
    pos = c.target.clone()
    env.contact.stance.fill_(True)
    stance = env.contact.stance

    def sample(previous):
        settled = c.steps >= round(env.cfg.settling_time / env.step_dt)
        placement = tracking.track_placement(env, pos, previous, settled)
        rewards.accumulate_standing(env, placement)

    sample(stance)
    assert not c.placed.any()
    c.steps.fill_(25)
    for _ in range(2):
        sample(stance)
    assert (env.events["completion"] == 4).all() and (env.events["accuracy"] == 4).all()
    assert (env.rates["hold"] == 3).all()
    stance[:, 0] = False
    sample(torch.ones_like(stance))
    sample(stance)
    stance.fill_(True)
    sample(stance)
    assert (env.events["liftoff"] == 1).all() and (env.events["completion"] == 4).all()
    c.advance(c.active, 5.)
    assert not c.index.any() and not c.stall.any()
    torch.testing.assert_close(pos, c.target)
    assert (rewards.still(env) == 1).all() and (rewards.stable(env) == 1).all()
    assert not rewards.speed(env).any()
    env.robot.data.root_lin_vel_w[:, 1] = 1
    env.robot.data.root_ang_vel_b[:, 2] = 2
    assert (rewards.still(env) < .01).all() and (rewards.stable(env) < .01).all()


def test_stationary_episode_cannot_promote_and_moving_segments_accumulate():
    from foothold_planning.mdp.metrics import Metrics

    env = make_env()
    env.cfg.decimation = 4
    env.cfg.confirmation = 2
    env.max_episode_length = 1000
    env.raw = {}
    env.manual = False
    c = env.cmd
    c.steps.fill_(1000)
    c.expected[:, 0] = torch.tensor([0., 30., 50., 50.])
    c.prior_hits[1:] = 21
    c.index[2] = 14
    c.index[3] = 13
    c.placed.fill_(True)
    metrics = Metrics(env)
    metrics.cycles.copy_(c.prior_hits + c.index)
    result = metrics.finish(env, torch.arange(4))
    assert env.schedule.level.flatten().tolist() == [0, 1, 1, 0]
    assert result["Curriculum/required_hits"].tolist() == [0., 21., 35., 35.]
    assert torch.isfinite(result["Curriculum/min_hit_ratio"]).all()
