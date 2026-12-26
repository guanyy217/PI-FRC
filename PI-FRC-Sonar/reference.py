"""Reference PI-FRC operator on two 1D training score vectors. No training driver or file access."""
import math
import torch

def _positive(a,b):
    """Average of the positive part of a line segment, integral over one unit."""
    delta=(a-b).abs()
    safe=torch.where(delta>0,delta,torch.ones_like(delta))
    return torch.where((a>=0)&(b>=0),(a+b)*0.5,
           torch.where((a<=0)&(b<=0),torch.zeros_like(a),torch.maximum(a,b).square()/(2*safe)))

def _sweep(q,d,top):
    """Start at the candidate threshold and move away with a shared height limit."""
    if len(d)<2:
        return top*0.
    cap=torch.minimum(torch.cummin(d[:-1],dim=0).values,top).clamp_min(0)
    return (q.diff()*_positive(d[:-1]-cap,d[1:]-cap)).sum()

def correction(q,d,j,top):
    """Removed mass. Negative evidence is unchanged. Both curves include the same cut."""
    return _sweep(q[:j+1].flip(0).neg(),d[:j+1].flip(0),top)+_sweep(q[j:],d[j:],top)

def _area(q,d):
    return (q.diff()*(d[:-1]+d[1:])*0.5).sum()

def _cdf(t,p,u,h):
    fp=(((t[:,None]-p[None,:])/h+1)*0.5).clamp(0,1).mean(1)
    fu=(((t[:,None]-u[None,:])/h+1)*0.5).clamp(0,1).mean(1)
    return (fp+fu)*0.5,fu-fp

def _curves(p,u,h):
    z=torch.cat((p,u))
    s,idx=z.sort(stable=True)
    end=torch.cat((torch.nonzero(s[:-1].detach()!=s[1:].detach()).flatten()+1,idx.new_tensor([len(s)])))
    j=torch.cat((idx.new_zeros(1),end))
    # The count at a tied score changes only once, independently of order within the tie.
    fp=torch.cat((s.new_zeros(1),(idx<len(p)).double().cumsum(0)))[j]/len(p)
    fu=torch.cat((s.new_zeros(1),(idx>=len(p)).double().cumsum(0)))[j]/len(u)
    q0=(fp+fu)*0.5;d0=fu-fp
    # Midpoints between distinct training scores. Average tied values for the branch derivative.
    group=torch.stack([s[a:b].mean() for a,b in zip(j[:-1].tolist(),j[1:].tolist())])
    cuts=(group[1:]+group[:-1])*0.5
    knots=torch.cat((z-h,z+h)).sort(stable=True).values
    qh,dh=_cdf(knots,p,u,h)
    qc,dc=_cdf(cuts,p,u,h)
    slots=torch.searchsorted(knots.detach(),cuts.detach()).tolist()
    return q0,d0,qh,dh,cuts,qc,dc,slots

def joint_reward(p,u,*,radius,rho):
    """One scalar to maximize, one cut to subtract at prediction, and audit data.
    Inputs are floating PyTorch vectors. No validation labels, proportions or identifiers.
    Reference branch enumeration is quadratic. It is not a release for large runs.
    The ordinary derivative only applies off ties and changes of rank / winning branch.
    """
    if not (math.isfinite(radius) and radius>0 and 0<rho<=1):
        raise ValueError('positive finite radius and 0 < rho <= 1 required')
    if any(t.ndim!=1 or t.numel()==0 or not t.is_floating_point() or not torch.isfinite(t).all() for t in (p,u)):
        raise ValueError('two nonempty finite floating vectors required')
    p,u=p.double(),u.double()
    q0,d0,qh,dh,cuts,qc,dc,slots=_curves(p,u,radius)
    if not len(cuts):
        raise ValueError('constant scores, no interior cutoff')
    common=torch.minimum(d0[1:-1],dc)
    base=(_area(q0,d0)+_area(qh,dh))*0.5
    def cost(i):
        j=slots[i]
        cap=common[i].clamp_min(0)
        qt=torch.cat((qh[:j],qc[i:i+1],qh[j:]))
        dt=torch.cat((dh[:j],dc[i:i+1],dh[j:]))
        return correction(q0,d0,i+1,cap),correction(qt,dt,j,cap)
    with torch.no_grad():
        mass=torch.stack([sum(cost(i))*0.5 for i in range(len(cuts))])
        # If no center has positive support the objective still retains all negative evidence.
        best=mass.min()
        tied=torch.nonzero(mass<=best+1.e-13).flatten()
        # Larger common separation, then first (smaller threshold) in ascending order.
        peak=common[tied].max()
        i=int(tied[common[tied]>=peak-1.e-13][0])
    r0,rh=cost(i)
    value=base-rho*(r0+rh)*0.5
    log=dict(index=i+1,raw=float(base.detach()),common=float(common[i].detach()),supported=bool(common[i].detach()>0),
             d0=float(d0[i+1].detach()),dh=float(dc[i].detach()),
             correction_hard=float(r0.detach()),correction_smooth=float(rh.detach()))
    return value,cuts[i],log

