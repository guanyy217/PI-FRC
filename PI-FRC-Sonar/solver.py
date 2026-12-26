import math, torch, numpy as np

from torch import nn

from shared import fast as original
from tie_rule import robust
from functools import partial
fast=partial(robust,original)

class VectorMLP(nn.Module):

    def __init__(self, dimensions, hidden=32):
        super().__init__()
        self.hidden = nn.Linear(dimensions, hidden)
        self.final_classifier = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.final_classifier(torch.tanh(self.hidden(x)))

def train(p,u,seed,c):
    assert seed in range(5)
    torch.manual_seed(seed)
    rng=np.random.RandomState(seed)
    net=VectorMLP(p.shape[1],hidden=c['width'])
    opt=torch.optim.Adam(net.parameters(),lr=c['lr'],weight_decay=c['wd'],foreach=False)
    for i in range(c['epochs']+1):
        a,b=rng.permutation(len(p)),rng.permutation(len(u))
        x=torch.cat([p[a],u[b]])
        v=net(x).flatten()
        l,r=v.split([len(p),len(u)])
        gain,cut,meta=fast(l,r,radius=c['h'],rho=c['rho'])
        loss=-gain
        if not torch.isfinite(loss) or not torch.isfinite(cut):raise ValueError('nonfinite gain/cut')
        if i>0:
            yield net,cut.item(),[gain.item(),cut.item(),meta['raw'],meta['common'],meta['d0'],meta['dh'],meta['correction_hard'],meta['correction_smooth'],grad]
        if i<c['epochs']:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=sum(t.grad.square().sum().item() for t in net.parameters())**.5
            if not math.isfinite(grad):raise ArithmeticError('gradient')
            opt.step()

def auc2(y,v):
    o=np.argsort(v,kind='stable');z=v[o];labels=y[o]
    i=np.flatnonzero(labels);m=len(i)
    total=2*int(i.sum())-m*(m-1)
    if np.any(z[1:]==z[:-1]):
        x=z[i]
        total=int((np.searchsorted(z,x,side='left')+np.searchsorted(z,x,side='right')-1).sum())-m*(m-1)
    return total

def score_model(net,x,c):
    with torch.no_grad():return torch.sigmoid(net(x).flatten().double()-c).numpy().copy()
