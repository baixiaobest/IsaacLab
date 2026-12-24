import torch
from types import SimpleNamespace
from foothold_planning.mdp.commands import Commands
from foothold_planning.mdp.curriculum import Curriculum,Schedule
from foothold_planning.foothold_generator import leg_ids

def test_sequence_partial_reset_and_speed():
    env=SimpleNamespace(num_envs=2,device="cpu",cfg=SimpleNamespace(length=2,offsets=[[0.,0.,0.]]*4))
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
