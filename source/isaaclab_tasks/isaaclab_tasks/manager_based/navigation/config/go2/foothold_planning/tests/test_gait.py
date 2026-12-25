from types import SimpleNamespace

import pytest
import torch

from foothold_planning.mdp.commands import switch_commands
from foothold_planning.mdp.gait import Gait
from foothold_planning.mdp.rewards import accumulate_gait, event, rate
from foothold_planning.mdp.tracking import clear_landed_swings, track_gait
from test_stationary import make_env


def setup_gait(n=1):
    env = make_env(n, probability=0.)
    env.cfg.min_swing_ratio = .30
    env.cfg.target_height = .30
    env.cfg.decimation = 4
    env.cmd.steps.fill_(25)
    env.robot.data.root_pos_w = env.robot.data.root_state_w[:, :3]
    env.robot.data.root_pos_w[:, 2] = .2
    env.robot.data.root_lin_vel_w[:, 2] = -2.
    env.contact.stance.fill_(True)
    env.events = {k: torch.zeros(n) for k in ("short_swing", "waiting_liftoff")}
    env.rates = {k: torch.zeros(n) for k in ("insufficient_support", "vertical_velocity", "base_height")}
    env.metrics = SimpleNamespace(gait=Gait(env))
    return env


def tick(env, stance, attempt=False, hit=False, release=False):
    old = env.contact.stance.clone()
    env.contact.stance[:] = torch.as_tensor(stance)
    landed = ~old & env.contact.stance
    vel = torch.zeros_like(env.cmd.target)
    vel[..., 0] = 2
    settled = env.cmd.steps >= round(env.cfg.settling_time / env.step_dt)
    sample = track_gait(env, old, landed & attempt, vel, settled)
    accumulate_gait(env, sample)
    env.metrics.gait.sample(env, sample, old, landed & hit)
    clear_landed_swings(env.cmd, env.contact.stance)
    env.metrics.gait.release(env.cmd, torch.full_like(landed, release))


def test_support_costs_and_settling():
    env = setup_gait(5)
    env.cmd.steps.zero_()
    contacts = torch.arange(4) < torch.arange(5)[:, None]
    tick(env, contacts)
    assert all(not v.any() for v in env.rates.values())
    env.cmd.steps.fill_(25)
    for _ in range(4):
        tick(env, contacts)
    assert rate(env, "insufficient_support").tolist() == [4, 1, 0, 0, 0]
    assert rate(env, "vertical_velocity").tolist() == [4] * 5
    assert rate(env, "base_height").tolist() == pytest.approx([.01] * 5)


@pytest.mark.parametrize("ticks,hz,cost", [(12, 2.5, .25), (24, 2.5, 0), (30, 2.5, 0), (15, 4., 0)])
@pytest.mark.parametrize("hit", [True, False])
def test_scored_timing(ticks, hz, cost, hit):
    env = setup_gait()
    env.cmd.frequency.fill_(hz)
    for _ in range(10):
        tick(env, True)
    for _ in range(ticks):
        tick(env, [0, 1, 1, 1])
    tick(env, True, attempt=True, hit=hit)
    tick(env, True)
    assert (event(env, "short_swing") * env.step_dt).item() == pytest.approx(cost)
    stats = env.metrics.gait.snapshot()
    assert stats["scored_swing_mean_s"].item() == pytest.approx(ticks * .005)
    assert stats["short_swing_rate"].item() == int(cost > 0)
    assert stats["swing_speed_mean_mps"].item() == stats["swing_speed_peak_mps"].item() == 2.
    if hit:
        assert stats["goal_to_hit_mean_s"].item() == pytest.approx((ticks + 11) * .005)
    else:
        assert stats["goal_to_hit_mean_s"].isnan().all()


def test_waiting_and_standing_are_not_scored_swings():
    env = setup_gait(2)
    env.cmd.waiting[0] = True
    env.cmd.stationary[1] = True
    tick(env, [0, 1, 1, 1])
    tick(env, [0, 1, 1, 1])
    tick(env, True)
    assert env.events["waiting_liftoff"].tolist() == [1, 0]
    assert not env.events["short_swing"].any()
    assert not env.metrics.gait.snapshot()["scored_swings"].any()
    assert env.metrics.gait.snapshot()["waiting_touchdown_ratio"][0] == 1.


def test_overlapping_release_windows_and_partial_reset():
    env = setup_gait(2)
    tick(env, True, release=True)
    tick(env, False, release=True)
    env.cmd.reset([0], env.robot.data.root_state_w[:1], env.schedule)
    env.metrics.gait.reset([0])
    for _ in range(18):
        tick(env, True)
    assert not env.metrics.gait.snapshot()["release_events"].any()
    tick(env, True)
    tick(env, True)
    stats = env.metrics.gait.snapshot()
    assert stats["release_events"].tolist() == [0, 2]
    assert stats["post_release_airborne_rate"][1] == .5
    assert stats["post_release_three_liftoff_rate"][1] == .5


def test_stop_protocol_discards_pending_swings_and_separates_phases():
    env = setup_gait()
    c = env.cmd
    c.stop_evaluation = True
    c.evaluation_command = torch.tensor([[.2, 2.5, 0.]])
    c.reset([0], env.robot.data.root_state_w, env.schedule)
    assert c.expected.item() == 25
    c.steps.fill_(499)
    tick(env, [1, 0, 0, 1])
    tick(env, [1, 0, 1, 0], release=True)
    assert c.swing_ticks.any()
    c.steps.fill_(500)
    c.segment_age.fill_(500)
    switch_commands(env, None)
    assert c.stationary.all() and not c.swing_ticks.any() and not c.release_history.any()
    tick(env, False)
    c.segment_age.fill_(50)
    tick(env, True)
    stats = env.metrics.gait.snapshot()
    assert stats["diagonal_support_ratio"] == stats["lateral_support_ratio"] == .5
    assert stats["transition_airborne_ratio"] == stats["standing_four_foot_support_ratio"] == 1
    assert stats["airborne_ratio"] == stats["standing_airborne_ratio"] == 0
