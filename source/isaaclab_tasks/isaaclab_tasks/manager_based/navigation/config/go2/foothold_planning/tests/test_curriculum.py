import pytest
import torch

from foothold_planning.mdp.curriculum import Curriculum, Schedule, hit_targets


def test_full_horizon_required_for_every_leg():
    freq = torch.tensor([1.5, 2., 2.5, 3., 3.5, 4., 2.51])
    expected, required = hit_targets(freq, 20., .7)
    assert required.tolist() == [21, 28, 35, 42, 49, 56, 36]
    assert expected[-1].item() == pytest.approx(50.2)
    hits = required[:, None].expand(-1, 4).clone()
    hits[0, 2] -= 1
    assert (hits.amin(1) >= required).tolist() == [False] + [True] * 6


def test_independent_progression_and_permanent_randomization():
    c = Curriculum(Schedule(), 130, "cpu")
    c.update([0, 1], torch.tensor([[False], [True]]))
    assert c.level[:3, 0].tolist() == [0, 1, 0]
    ids = torch.arange(2, 130)
    for _ in range(7):
        c.update(ids, torch.ones(128, 1, dtype=torch.bool))
    assert (c.level[ids] == 7).all() and not c.completed.any()
    c.update(ids, torch.ones(128, 1, dtype=torch.bool))
    assert c.completed[ids].all() and not c.completed[:2].any()
    before = c.level.clone()
    c.update(ids, torch.zeros(128, 1, dtype=torch.bool))
    assert (before[ids] != c.level[ids]).any() and c.completed[ids].all()
    assert c.level.min() >= 0 and c.level.max() <= 7
    assert c.level[:2, 0].tolist() == [0, 1]


def test_level_table_and_frozen_mode():
    c = Curriculum(Schedule(frozen=True), 8, "cpu")
    c.level[:, 0] = torch.arange(8)
    c.update(slice(None), torch.ones_like(c.completed))
    strides, frequency, tolerance = c.parameters(slice(None))
    assert strides.flatten().tolist() == pytest.approx([.1, .13, .16, .19, .22, .25, .25, .25])
    assert tolerance.flatten().tolist() == pytest.approx([.07] * 6 + [.06, .05])
    assert (frequency >= 1.5).all() and (frequency.flatten() <= c.upper).all()
    assert (strides.flatten() * c.upper)[5:].tolist() == [1.] * 3


def test_mixed_reset_batch_uses_full_horizon_even_on_early_exit():
    from types import SimpleNamespace
    from foothold_planning.mdp.metrics import Metrics

    schedule = Curriculum(Schedule(), 3, "cpu")
    c = SimpleNamespace(index=torch.tensor([[21, 21, 21, 21], [56, 56, 56, 55], [8, 8, 8, 8]]),
                        frequency=torch.tensor([[1.5], [4.], [2.5]]), steps=torch.tensor([[1000], [1000], [200]]),
                        stall=torch.zeros(3, 4), stride=torch.full((3, 1), .1), speed=torch.ones(3, 1))
    c.prior_hits = torch.zeros_like(c.index)
    c.expected = c.frequency * 20.
    env = SimpleNamespace(schedule=schedule, cmd=c, num_envs=3, device="cpu", max_episode_length=1000,
                          step_dt=.02, physics_dt=.005, raw={}, manual=False,
                          cfg=SimpleNamespace(decimation=4, confirmation=2, episode_length_s=20., settling_time=.5))
    metrics = Metrics(env)
    metrics.cycles.copy_(c.index)
    result = metrics.finish(env, torch.arange(3))
    assert result["Curriculum/required_hits"].tolist() == [21, 56, 35]
    assert schedule.level.flatten().tolist() == [1, 0, 0]
    env.manual = True
    metrics.finish(env, torch.arange(3))
    assert schedule.level.flatten().tolist() == [1, 0, 0]
