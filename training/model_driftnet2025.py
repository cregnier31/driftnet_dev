"""2025 publication-inspired reference; temporal decoding is an explicit adaptation."""
import torch
from torch import nn
from model_oceanix import ConvLSTMCell

def initial_encoding(grid, days):
    # prepare.py centers coordinates at the exact release, (0,0) km.
    d = -grid.norm(dim=1)
    d = d - d.amin(dim=(1,2), keepdim=True)
    first = d / d.amax(dim=(1,2), keepdim=True).clamp_min(1e-8)
    return torch.cat((first[:,None], torch.ones_like(first[:,None]).expand(-1,days-1,-1,-1)),1)

class DriftNet2025(nn.Module):
    """Daily 3->F encoder, ConvLSTM, F->2 logits, interpolated to 6-hour outputs.

    The two logits are interpreted as midpoint and end-of-day maps.
    Linear interpolation from the preceding endpoint supplies quarter-day maps.
    This is an adaptation, not a verified published temporal layout.
    """
    def __init__(self, features=64, kernel=3, input_channels=2):
        super().__init__()
        self.input_channels = input_channels
        self.encoder = nn.Sequential(nn.Conv2d(input_channels+1,features,3,padding=1),nn.LeakyReLU())
        self.cell = ConvLSTMCell(features,features,kernel)
        self.decoder = nn.Conv2d(features,2,3,padding=1)

    def forward(self,uv,initial,mask,grid,return_pdf=False):
        b,days,c,h,w = uv.shape
        if c != self.input_channels or days not in (6,9) or not mask.flatten(1).any(1).all():
            raise ValueError("Expected configured channels, 6/9 daily fields and nonempty wet masks")
        y0 = initial_encoding(grid,days)
        state = None
        # Cached Gaussian is used only as the initial probability for interpolation.
        p0 = initial.masked_fill(~mask.bool(),0).flatten(1)
        p0 = p0 / p0.sum(1,keepdim=True).clamp_min(1e-12)
        outputs = []
        prev = p0
        for day in range(days):
            x = self.encoder(torch.cat((uv[:,day],y0[:,day,None]),1))
            state = self.cell(x,state)
            p = self.decoder(state[0]).masked_fill(~mask[:,None].bool(),float("-inf")).flatten(2).softmax(-1)
            mid,end = p.unbind(1)
            outputs.extend(((prev+mid)*0.5,mid,(mid+end)*0.5,end))
            prev = end
        pdf = torch.stack(outputs,1)
        pred = torch.einsum("bts,bcs->btc",pdf,grid.flatten(2))
        if return_pdf:
            return pred,pdf.reshape(b,4*days,h,w)
        return pred
