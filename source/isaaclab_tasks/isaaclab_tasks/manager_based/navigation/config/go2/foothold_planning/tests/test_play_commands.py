from types import SimpleNamespace

import pytest
import torch

from foothold_planning.mdp.commands import Commands
from foothold_planning.mdp.curriculum import Curriculum, Schedule
from foothold_planning.mdp.touchdown import Contacts


def commands(timed=True, coupled=True, gap=1):
    cfg = SimpleNamespace(
        length=4, offsets=((0., 0., 0.),) * 4, travel_direction_range_deg=(0., 0.),
        travel_speed_range_mps=(0.5, 0.5), stride_range_m=(0.1, 0.1),
        scheduled_advancement=timed, speed_dependent_spacing=coupled,
        step_frequency_hz=2.5, max_step_difference=gap,
    )
    c = Commands(SimpleNamespace(cfg=cfg, num_envs=2, device="cpu", physics_dt=0.005))
    reset(c, [0, 1])
    return c


def reset(c, ids):
    root = torch.zeros(len(ids), 7)
    root[:, 3] = 1
    c.reset(ids, root, Curriculum(Schedule()))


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
    for coupled, stride in [(True, 0.2), (False, 0.1)]:
        c = commands(False, coupled, None)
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
