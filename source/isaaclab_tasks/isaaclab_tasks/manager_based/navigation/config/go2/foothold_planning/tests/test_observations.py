import math
import pytest
import torch
from foothold_planning.foothold_generator import generate,rotate,yaw

@pytest.mark.parametrize("degrees",[0,90,-90,180])
def test_frames(degrees):
    a=math.radians(degrees)/2
    w,z=math.cos(a),math.sin(a)
    # Add roll while preserving yaw.
    root=torch.tensor([[4.,-3.,.3,w*math.cos(.2),w*math.sin(.2),z*math.sin(.2),z*math.cos(.2)]])
    offsets=torch.randn(4,3)
    seq=generate(root,offsets,torch.tensor([[.1]]),3)
    actual=rotate(seq[:,0]-root[:,None,:3],-yaw(root[:,3:]))
    torch.testing.assert_close(actual.flatten(),(offsets+torch.tensor([.1,0.,-.3])).flatten())
