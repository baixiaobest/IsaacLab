import math

import torch
from types import SimpleNamespace
from foothold_planning.mdp.commands import Commands
from foothold_planning.mdp.curriculum import Curriculum,Schedule
from foothold_planning.foothold_generator import leg_ids

def test_sequence_partial_reset_and_speed():
    cfg = SimpleNamespace(
        scheduled_advancement=True, max_step_difference=1, length=2, offsets=[[0., 0., 0.]] * 4, travel_direction_range_deg=(0., 0.),
        frequency_range_hz=None, stride_range_m=None,
    )
    env = SimpleNamespace(num_envs=2, device="cpu", physics_dt=.005, cfg=cfg)
    cfg.scheduled_advancement = False
    cfg.max_step_difference = None
    c=Commands(env)
    schedule=Curriculum(Schedule(), 2, "cpu")
    root=torch.tensor([[1.,2.,.4,1.,0.,0.,0.]]*2)
    c.reset([0,1],root,schedule)
    torch.testing.assert_close(c.target[0,0],torch.tensor([1.1,2.,0.]))
    hit=torch.tensor([[True,False,True,False],[False]*4])
    c.advance(hit,.005)
    assert c.index[0].tolist()==[1,0,1,0]
    c.advance(hit,.005)
    assert c.target[0,0,0].item()==torch.tensor(1.2).item()
    for _ in range(27):
        c.sample_speed(torch.ones(2,3))
        assert (c.mean==1).all()
    c.reset([1],root[1:],schedule)
    assert c.steps[:,0].tolist()==[27,0] and c.index[0,0]==2
    assert leg_ids(["RL_foot","RR_foot","FR_foot","FL_foot"])==[3,2,0,1]



def test_evaluation_direction_translates_each_stance_in_reset_yaw_frame():
    env = SimpleNamespace(
        num_envs=1, device="cpu", physics_dt=.005,
        cfg=SimpleNamespace(
            scheduled_advancement=True, max_step_difference=1, length=2, offsets=[[0.2, 0.1, 0.0]] * 4, travel_direction_range_deg=(-180., 180.),
            frequency_range_hz=(1.5, 4.0), stride_range_m=(0.17, 0.20),
        ),
    )
    commands = Commands(env)
    commands.evaluation_command = (0.15, 0.25, math.pi / 2)
    schedule = Curriculum(Schedule(frozen=True, fixed_evaluation=True), 1, "cpu")
    q = math.sqrt(0.5)
    root = torch.tensor([[1.0, 2.0, 0.4, q, 0.0, 0.0, q]])
    commands.reset([0], root, schedule)

    torch.testing.assert_close(commands.direction[0], torch.tensor([-1.0, 0.0]))
    torch.testing.assert_close(commands.sequence[0, :, 0], torch.tensor([[0.75, 2.2, 0.0], [0.60, 2.2, 0.0]]))
    torch.testing.assert_close(commands.tol, torch.tensor([[0.05]]))
    torch.testing.assert_close(commands.speed, torch.tensor([[0.25]]))
    torch.testing.assert_close(commands.sample_speed(torch.tensor([[-0.25, 0.0, 0.0]])), torch.tensor([0.25]))



def test_training_directions_are_seeded_per_environment_and_survive_partial_reset():
    cfg = SimpleNamespace(
        scheduled_advancement=True, max_step_difference=1, length=2, offsets=[[0.2, 0.1, 0.0]] * 4, travel_direction_range_deg=(-180., 180.),
        frequency_range_hz=None, stride_range_m=None,
    )
    env = SimpleNamespace(num_envs=2, device="cpu", physics_dt=.005, cfg=cfg)
    commands = Commands(env)
    schedule = Curriculum(Schedule(), 2, "cpu")
    root = torch.tensor([[0., 0., 0.4, 1., 0., 0., 0.]] * 2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        commands.reset([0, 1], root, schedule)
        directions = commands.direction.clone()
        sequence = commands.sequence.clone()
        assert not torch.allclose(directions[0], directions[1])
        torch.testing.assert_close(sequence[:, 1, 0, :2] - sequence[:, 0, 0, :2], directions * 0.10)

        torch.manual_seed(42)
        commands.reset([0, 1], root, schedule)
        torch.testing.assert_close(commands.sequence, sequence)
        commands.reset([1], root[1:], schedule)
        torch.testing.assert_close(commands.sequence[0], sequence[0])
        torch.testing.assert_close(commands.direction[0], directions[0])
        assert not torch.allclose(commands.direction[1], directions[1])


def test_play_speeds_and_strides_are_seeded_per_environment():
    cfg = SimpleNamespace(
        scheduled_advancement=True, max_step_difference=1, length=2, offsets=[[0.2, 0.1, 0.0]] * 4, travel_direction_range_deg=(-180., 180.),
        frequency_range_hz=(1.5, 4.0), stride_range_m=(0.10, 0.20),
    )
    commands = Commands(SimpleNamespace(num_envs=2, device="cpu", physics_dt=.005, cfg=cfg))
    schedule = Curriculum(Schedule(level=7, frozen=True), 2, "cpu")
    root = torch.tensor([[0., 0., 0.4, 1., 0., 0., 0.]] * 2)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        commands.reset([0, 1], root, schedule)
        speeds = commands.speed.clone()
        sequence = commands.sequence.clone()
        strides = (sequence[:, 1, 0, :2] - sequence[:, 0, 0, :2]).norm(dim=1)
        assert ((0.15 <= speeds) & (speeds <= 0.8)).all()
        assert ((0.10 <= strides) & (strides <= 0.20)).all()
        torch.testing.assert_close(speeds, commands.frequency * commands.stride)
        assert not torch.allclose(speeds[0], speeds[1])
        assert not torch.allclose(strides[0], strides[1])

        torch.manual_seed(42)
        commands.reset([0, 1], root, schedule)
        torch.testing.assert_close(commands.speed, speeds)
        torch.testing.assert_close(commands.sequence, sequence)
        commands.reset([1], root[1:], schedule)
        torch.testing.assert_close(commands.speed[0], speeds[0])
        torch.testing.assert_close(commands.sequence[0], sequence[0])
        assert not torch.allclose(commands.speed[1], speeds[1])
        new_stride = (commands.sequence[1, 1, 0, :2] - commands.sequence[1, 0, 0, :2]).norm()
        assert not torch.allclose(new_stride, strides[1])
