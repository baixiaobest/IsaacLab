import torch
from foothold_planning.mdp.touchdown import Contacts

def test_snapshots_and_retry():
    state=Contacts(2,"cpu")
    active=torch.ones(2,4,dtype=torch.bool)
    def sample(force,x=0.,target=0.):
        p=torch.zeros(2,4,3)
        p[:,:,0]=x
        return state.sample(torch.full((2,4),force),p,torch.full_like(p,target),active,.07)
    for f in [10,10,10,0,10,0,0,10,0,10]:
        assert not sample(f)[0].any()
    state.reset([1])
    attempt,hit,bonus,*_=sample(10,.3,.2)
    assert hit[0].all() and not attempt[1].any() and (bonus[0]==1).all()
    assert not sample(10)[0].any()
    for x in (.08,.08,.05):
        for f in (0,0,10):assert not sample(f,x)[0].any()
        attempt,hit,bonus,*_=sample(10,x)
        assert attempt.all() and hit.all()==(x<.07) and (bonus>0).all()==(x<.07)
    active.fill_(False)
    for f in (0,0,10,10):assert not sample(f)[0].any()


def test_settling_bounce():
    state = Contacts(1, "cpu")
    for i, f in enumerate([8, 8, 0, 0, 8, 8, 0, 0, 8, 8]):
        attempt = state.sample(torch.full((1,4), f), state.point, state.goal, ~state.stance,
                               .07, settled=i >= 4)[0]
        assert attempt.all().item() == (i == 9)
