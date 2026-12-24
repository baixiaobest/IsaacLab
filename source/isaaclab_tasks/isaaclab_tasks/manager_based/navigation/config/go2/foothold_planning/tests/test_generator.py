import math

import torch
from types import SimpleNamespace
from foothold_planning.mdp.commands import Commands
from foothold_planning.mdp.curriculum import Curriculum,Schedule
from foothold_planning.foothold_generator import leg_ids

def test_sequence_partial_reset_and_speed():
    env=SimpleNamespace(num_envs=2,device="cpu",cfg=SimpleNamespace(length=2,offsets=[[0.,0.,0.]]*4,travel_direction_range_deg=(0.,0.)))
    c=Commands(env)
    schedule=Curriculum(Schedule())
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
        num_envs=1, device="cpu",
        cfg=SimpleNamespace(length=2, offsets=[[0.2, 0.1, 0.0]] * 4, travel_direction_range_deg=(-180., 180.)),
    )
    commands = Commands(env)
    commands.evaluation_command = (0.15, 0.25, math.pi / 2)
    schedule = Curriculum(Schedule(frozen=True, fixed_evaluation=True))
    q = math.sqrt(0.5)
    root = torch.tensor([[1.0, 2.0, 0.4, q, 0.0, 0.0, q]])
    commands.reset([0], root, schedule)

    torch.testing.assert_close(commands.direction[0], torch.tensor([-1.0, 0.0]))
    torch.testing.assert_close(commands.sequence[0, :, 0], torch.tensor([[0.75, 2.2, 0.0], [0.60, 2.2, 0.0]]))
    torch.testing.assert_close(commands.tol, torch.tensor([[0.05]]))
    torch.testing.assert_close(commands.speed, torch.tensor([[0.25]]))
    torch.testing.assert_close(commands.sample_speed(torch.tensor([[-0.25, 0.0, 0.0]])), torch.tensor([0.25]))



def test_training_directions_are_seeded_per_environment_and_survive_partial_reset():
    cfg = SimpleNamespace(length=2, offsets=[[0.2, 0.1, 0.0]] * 4, travel_direction_range_deg=(-180., 180.))
    env = SimpleNamespace(num_envs=2, device="cpu", cfg=cfg)
    commands = Commands(env)
    schedule = Curriculum(Schedule())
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
