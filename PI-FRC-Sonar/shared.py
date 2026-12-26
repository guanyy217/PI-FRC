"""Exact common-cut objective. Only the evaluation order of the frozen operator is changed."""
import numpy as np,torch
from reference import correction,_area
from envelope import evaluate
def block(z):
    return z.detach().contiguous().numpy()
def fast(p,u,*,radius,rho):
    assert radius>0 and 0<=rho<=1
    n,m=len(p),len(u);z=torch.cat([p,u]).double()
    s,o=z.sort(stable=True)
    where=torch.nonzero(s[1:].detach()!=s[:-1].detach()).flatten()+1
    if not len(where):raise ValueError('constant scores')
    edges=torch.cat([o.new_zeros(1),where,o.new_tensor([n+m])])
    if len(where)==len(z)-1: vals=s
    else:
        counts=edges.diff()
        vals=s.new_zeros(len(counts)).scatter_add_(0,torch.repeat_interleave(torch.arange(len(counts)),counts),s)/counts
    mids=(vals[1:]+vals[:-1])*.5
    fp=torch.cat([s.new_zeros(1),(o<n).double().cumsum(0)])[edges]/n
    fu=torch.cat([s.new_zeros(1),(o>=n).double().cumsum(0)])[edges]/m
    q0,d0=.5*(fp+fu),fu-fp
    # Merge exact uniform CDF knots and candidate midpoints. Integrate their slopes.
    N=len(s)
    x,ix=torch.cat([z-radius,z+radius,mids]).sort(stable=True)
    ixn=ix.numpy()
    mid=np.flatnonzero(ixn>=2*N).astype(np.int32)
    # Inclusive endpoints match the derivative of clamp used in the reference,
    # also for duplicate scores. Sum each group's affine pieces by sorted indices.
    lower=torch.searchsorted((s+radius).detach(),x.detach(),right=False)
    upper=torch.searchsorted((s-radius).detach(),x.detach(),right=True)
    def calc(mask,size):
        a=mask.double()
        count=torch.cat([s.new_zeros(1),a.cumsum(0)])
        vals=torch.cat([s.new_zeros(1),(a*s).cumsum(0)])
        length=count[upper]-count[lower]
        return (count[lower]+((x+radius)*length-(vals[upper]-vals[lower]))/(2*radius))/size
    fl=(calc(o<n,n),calc(o>=n,m))
    qh,dh=(fl[0]+fl[1])*.5,fl[1]-fl[0]
    dd0,qq0,ddh,qqh=[block(t) for t in (d0,q0,dh,qh)]
    cap=np.minimum(dd0[1:-1],ddh[mid]);out=np.zeros_like(cap)
    for q,d,ids in [(qq0,dd0,np.arange(1,len(d0)-1,dtype='i4')),(qqh,ddh,mid)]:
        evaluate(q,d,ids,cap,out)
    tied=np.flatnonzero(out>=out.max()-2.e-13)
    i=int(tied[cap[tied]>=cap[tied].max()-1.e-13][0]);j=int(mid[i])
    k=torch.minimum(d0[i+1],dh[j]).clamp_min(0)
    # Other candidate midpoints are redundant on straight segments.
    keep=(ixn<2*N);keep[j]=True
    qh=qh[keep];dh=dh[keep];j-=i
    r0=correction(q0,d0,i+1,k);rh=correction(qh,dh,j,k)
    raw=(_area(q0,d0)+_area(qh,dh))*.5
    val=raw-rho*.5*(r0+rh)
    return val,mids[i],dict(index=i+1,common=float(cap[i]),supported=bool(cap[i]>0),raw=raw.item(),
        d0=d0[i+1].item(),dh=dh[j].item(),correction_hard=r0.item(),correction_smooth=rh.item())
