from types import SimpleNamespace
import torch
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
