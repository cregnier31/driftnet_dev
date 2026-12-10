"""Fast tensor/gradient checks; run: python training/test_model_oceanix.py"""
import torch
from model_oceanix import OceanixDriftNet

def main():
    torch.manual_seed(42)
    net = OceanixDriftNet(features=4, recurrent_hidden=5, recurrent_kernel=3)
    for days in (6, 9):
        b, size = 2, 16
        uv = torch.randn(b, days, 2, size, size)
        mask = torch.ones(b, size, size, dtype=torch.bool)
        mask[:, :2, :] = False
        initial = torch.zeros(b, size, size)
        grid = torch.randn(b, 2, size, size) * 25
        pred, pdf = net(uv, initial, mask, grid, return_pdf=True)
        assert pred.shape == (b, days * 4, 2)
        assert pdf.shape == (b, days * 4, size, size)
        assert torch.allclose(pdf.sum(dim=(-2, -1)), torch.ones(b, days * 4), atol=1e-5)
        assert (pdf[:, :, :2] == 0).all()
        loss = pred.square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        net.zero_grad(set_to_none=True)
        print(f"PASS: {days} days -> {days * 4} trajectories/PDFs; finite gradients")

if __name__ == "__main__":
    main()
