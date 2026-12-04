import torch
from model import DriftNet

def test_forward_backward():
    model=DriftNet(hidden=4)
    uv=torch.randn(2,9,2,8,8)
    initial=torch.ones(2,8,8)
    mask=torch.ones(2,8,8,dtype=torch.bool)
    mask[:,0]=False
    y,x=torch.meshgrid(torch.arange(8.),torch.arange(8.),indexing="ij")
    grid=torch.stack([x,y]).repeat(2,1,1,1)
    pred=model(uv,initial,mask,grid)
    assert pred.shape==(2,36,2)
    assert torch.isfinite(pred).all()
    pred.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
