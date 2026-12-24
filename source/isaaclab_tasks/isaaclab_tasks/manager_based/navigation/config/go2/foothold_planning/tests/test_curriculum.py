import pytest
from foothold_planning.mdp.curriculum import Curriculum,Schedule

def test_promotion():
    s=Curriculum(Schedule())
    for i, speed in enumerate((0.125, 0.30, 0.475, 0.65, 0.825, 1.0, 1.0, 1.0)):
        stride=min(.1+i*.02,.2)
        assert s.parameters()==pytest.approx((stride,speed,.07-max(0,i-5)*.01))
        s.update([0]*21+[5]*79)
        assert s.level==i
        s.update([5]*2)
        assert not s.window
    s.cfg.frozen=True
    s.level=0
    s.update([5]*100)
    assert s.level==0
