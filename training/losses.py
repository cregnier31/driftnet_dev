"""Lagrangian objectives following the supplied 2025 learning scheme."""
import torch

def paper2025_loss(pred,target,scale=None,alpha=0.6,beta=0.4):
    # Cache targets are relative to the exact release at (0,0) km.
    d = (pred-target).norm(dim=-1)
    mse = d.square().mean()
    if scale is not None:
        if scale <= 0:
            raise ValueError("scale must be positive")
        mse = mse / scale**2
    path = torch.cat((torch.zeros_like(target[:,:1]),target),1)
    denom = path.diff(dim=1).norm(dim=-1).cumsum(1).sum(1)
    valid = denom > 1e-6
    liu = (d.sum(1)[valid]/denom[valid]).mean() if valid.any() else mse*0
    return alpha*mse+beta*liu
