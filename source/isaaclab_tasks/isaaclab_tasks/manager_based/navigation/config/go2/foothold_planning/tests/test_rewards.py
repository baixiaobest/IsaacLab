from types import SimpleNamespace
import torch
from foothold_planning.mdp import rewards
from foothold_planning.mdp.rewards import event
from foothold_planning.mdp.terminations import classify

def test_integrated_event():
    env=SimpleNamespace(events={"completion":torch.tensor([2.])},step_dt=.02)
    assert event(env,"completion")*.02==2

def test_termination_priority():
    cmd=SimpleNamespace(index=torch.tensor([[1]*4,[1]*4,[0]*4,[0]*4]),target=torch.zeros(4,4,3),stall=torch.zeros(4,4))
    cmd.stall[2,0]=5.
    data=SimpleNamespace(root_pos_w=torch.zeros(4,3),projected_gravity_b=torch.tensor([[0.,0.,-1.]]*4))
    env=SimpleNamespace(cmd=cmd,robot=SimpleNamespace(data=data),cfg=SimpleNamespace(length=1,stall_timeout=4.,max_distance=.8),
        base_count=torch.tensor([2,0,0,0]),fallen=torch.zeros(4,dtype=torch.bool),episode_length_buf=torch.full((4,),999),max_episode_length=1000)
    classify(env)
    assert [env.reasons[k].nonzero().item() for k in ("fall","success","stall","timeout")]==[0,1,2,3]


def test_physics_costs_include_transient_contact():
    """A one-tick collision survives decimation, while a missed landing pays once."""
    data = SimpleNamespace(applied_torque=torch.tensor([[2., -3.]]), joint_vel=torch.tensor([[4., 5.]]))
    env = SimpleNamespace(
        robot=SimpleNamespace(data=data), forbidden=[1, 2], step_dt=.02, cfg=SimpleNamespace(decimation=4),
        contact=SimpleNamespace(stance=torch.tensor([[True, False, True, False]])),
        events={key: torch.zeros(1) for key in ("completion", "accuracy", "miss")},
        rates={key: torch.zeros(1) for key in ("slip", "power", "torque", "collision")},
    )
    velocity = torch.tensor([[[3., 4., 8.], [9., 0., 0.], [0., 0., 1.], [0., 0., 0.]]])
    force = torch.tensor([[[20., 0., 0.], [11., 0., 0.], [10., 0., 0.]]])
    attempt = torch.tensor([[True, False, True, False]])
    hit = torch.tensor([[True, False, False, False]])
    for _ in range(4):
        slip, power = rewards.accumulate_contact(env, attempt, hit, hit.float(), velocity, force)
        assert slip.item() == 5 and power.item() == 23
        force.zero_()
        attempt.zero_()
        hit.zero_()
    assert rewards.rate(env, "collision").item() == .25
    assert rewards.rate(env, "torque").item() == 13
    assert all(value.item() == 1 for value in env.events.values())


def test_standing_accuracy_uses_height_but_hold_uses_horizontal_error():
    from test_stationary import make_env
    from foothold_planning.mdp.tracking import track_placement

    env = make_env(1, probability=1.)
    stance = env.contact.stance
    stance.fill_(True)
    pos = env.cmd.target.clone()
    pos[:, :, 2] += env.cmd.tol
    placement = track_placement(env, pos, stance, torch.ones_like(env.cmd.stationary))
    assert placement.reached.all()
    rewards.accumulate_standing(env, placement)
    assert env.rates["hold"].item() == 1
    torch.testing.assert_close(env.events["accuracy"], 4 * torch.tensor([-1.]).exp())
