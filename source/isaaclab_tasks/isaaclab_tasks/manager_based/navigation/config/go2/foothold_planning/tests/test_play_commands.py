from types import SimpleNamespace

import pytest
import torch

from foothold_planning.mdp.commands import Commands
from foothold_planning.mdp.curriculum import Curriculum, Schedule
from foothold_planning.mdp.touchdown import Contacts


def commands(timed=True, stride=0.2, gap=1):
    cfg = SimpleNamespace(
        length=4, offsets=((0., 0., 0.),) * 4, travel_direction_range_deg=(0., 0.),
        frequency_range_hz=(2.5, 2.5), stride_range_m=(stride, stride),
        scheduled_advancement=timed,
        max_step_difference=gap,
    )
    c = Commands(SimpleNamespace(cfg=cfg, num_envs=2, device="cpu", physics_dt=0.005))
    reset(c, [0, 1])
    return c


def reset(c, ids):
    root = torch.zeros(len(ids), 7)
    root[:, 3] = 1
    c.reset(ids, root, Curriculum(Schedule(), 2, "cpu"))


def tick(c, hits=(0, 0, 0, 0)):
    c.advance(c.active & torch.tensor(hits, dtype=torch.bool), 0.005)


def test_period_and_late_hit():
    c = commands(gap=None)
    for _ in range(79):
        tick(c, (1, 0, 0, 0))
    assert c.index[0].tolist() == [1, 0, 0, 0]
    assert c.target[0, 0, 0].item() == pytest.approx(0.2)
    tick(c)
    assert c.target[0, 0, 0].item() == pytest.approx(0.4)
    tick(c, (1, 1, 0, 0))
    assert c.waiting[0].tolist() == [True, False, False, False]
    assert c.age[0, 1] == 0
    reset(c, [1])
    assert c.waiting[0, 0] and c.active[1].all()
    assert not c.index[1].any() and not c.age[1].any()


def test_two_step_lead_allows_one_more_target_then_waits_for_lagging_leg():
    c = commands(gap=2)
    for _ in range(160):  # Two periods at 2.5 Hz.
        tick(c, (1, 1, 0, 1))
    assert c.index[0].tolist() == [2, 2, 0, 2]
    assert c.waiting[0].tolist() == [True, True, False, True]
    tick(c, (0, 0, 1, 0))
    assert c.active.all()


def test_gap_and_finish():
    c = commands(timed=False)
    for _ in range(4):
        tick(c, (1, 1, 0, 1))
        for _ in range(10):
            tick(c, (1, 1, 0, 1))
        assert c.active[0].tolist() == [False, False, True, False]
        assert not c.stall[c.waiting].any()
        tick(c, (0, 0, 1, 0))
        assert (c.index == c.index[:, :1]).all()
    assert not c.active.any()
    torch.testing.assert_close(c.target, c.sequence[:, -1])


def test_spacing_only_and_original():
    for stride in (0.2, 0.1):
        c = commands(False, stride, None)
        tick(c, (1, 0, 0, 0))
        tick(c, (1, 0, 0, 0))
        assert c.target[0, 0, 0].item() == pytest.approx(3 * stride)


def test_no_scoring_while_waiting():
    c = commands()
    contact = Contacts(2, "cpu")
    for i, force in enumerate((10., 0., 10., 0., 10., 0., 10.)):
        attempt, hit, accuracy, *_ = contact.sample(
            torch.full((2, 4), force), c.target, c.target, c.active, c.tol, samples=1
        )
        assert attempt.any().item() == (i == 2)
        assert hit.any().item() == (i == 2)
        assert accuracy.any().item() == (i == 2)
        c.advance(hit, 0.005)
    assert (c.index == 1).all()


def test_different_frequencies_release_independently():
    c = commands(gap=None)
    c.frequency_range = (4., 4.)
    reset(c, [1])
    assert c.period_ticks[:, 0].tolist() == [80, 50]
    for _ in range(50):
        tick(c, (1, 0, 0, 0))
    assert c.waiting[:, 0].tolist() == [True, False]


def test_waiting_taps_are_counted_without_affecting_placement():
    from foothold_planning.mdp.metrics import Metrics

    c = commands()
    env = SimpleNamespace(cmd=c, num_envs=2, device="cpu", max_episode_length=1000,
                          step_dt=.02, physics_dt=.005, contact=Contacts(2, "cpu"),
                          cfg=SimpleNamespace(decimation=4, confirmation=2, length=4, settling_time=.5))
    metrics = Metrics(env)
    c.steps.fill_(50)
    c.waiting[0] = True
    env.contact.stance.fill_(True)
    zero = torch.zeros_like(c.stall)
    metrics.sample(env, torch.zeros_like(c.waiting), zero, zero, zero, zero[:, 0], zero[:, 0],
                   torch.zeros_like(c.waiting))
    values = metrics.snapshot(env)
    assert values["waiting_touchdowns"].tolist() == [4, 0]
    assert values["physical_frequency_hz"].tolist() == [2, 2]
    assert not metrics.cycles.any()
