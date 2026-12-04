"""DriftNet-inspired baseline, not a verbatim reproduction."""
import torch
from torch import nn

class ConvLSTMCell(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gates = nn.Conv2d(2*hidden,4*hidden,3,padding=1)
    def forward(self,x,h,c):
        i,f,o,g = self.gates(torch.cat([x,h],1)).chunk(4,1)
        c = f.sigmoid()*c+i.sigmoid()*g.tanh()
        return o.sigmoid()*c.tanh(),c

class DriftNet(nn.Module):
    def __init__(self, hidden=16, steps=36):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(4,hidden,3,padding=1),nn.LeakyReLU())
        self.cell = ConvLSTMCell(hidden)
        self.decoder = nn.Conv2d(hidden,4,3,padding=1)
        self.steps = steps
    def forward(self,uv,initial,mask,grid):
        outputs=[]
        h=c=None
        for t in range(uv.shape[1]):
            x=self.encoder(torch.cat([uv[:,t],initial[:,None],mask[:,None].float()],1))
            if h is None:
                h=torch.zeros_like(x)
                c=torch.zeros_like(x)
            h,c=self.cell(x,h,c)
            outputs.append(self.decoder(h))
        logits=torch.cat(outputs,1)
        if logits.shape[1]!=self.steps:
            raise ValueError("Expected four predictions per input day")
        logits=logits.masked_fill(~mask[:,None],float("-inf"))
        p=logits.flatten(2).softmax(-1)
        return torch.einsum("bts,bcs->btc",p,grid.flatten(2))
