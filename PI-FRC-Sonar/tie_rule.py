"""Specify a training derivative convention for repeated scores, retaining the original forward operator.
Single precision network outputs are evaluated in double precision. No labels or model metadata.
"""
import numpy as np
import torch

def derivative(p,u,h):
    """Derivative of half the noisy AUC; keep empirical order frozen for the unsmoothed summand."""
    def side(z,w):
        w=np.sort(w)
        pre=np.r_[0.,np.cumsum(w)]
        a=np.searchsorted(w,z-2*h)
        b=np.searchsorted(w,z)
        c=np.searchsorted(w,z+2*h,'right')
        return np.maximum(0.,(b-a)*(2*h-z)+pre[b]-pre[a]+(c-b)*(2*h+z)+pre[b]-pre[c])
    return np.r_[side(p,u),-side(u,p)]/(8*h*h*len(p)*len(u))

def average_tied(values,grad):
    v,inv,counts=np.unique(values,return_inverse=True,return_counts=True)
    g=np.bincount(inv,weights=grad,minlength=len(v))/counts
    return g[inv]

def robust(fn,p,u,*,radius,rho):
    if not torch.is_grad_enabled() or not (p.requires_grad or u.requires_grad):
        return fn(p,u,radius=radius,rho=rho)
    n=p.numel()
    z=torch.cat([p,u]).double()
    a=z.detach().cpu().numpy()
    s=np.sort(a)
    tied=bool((s[1:]==s[:-1]).any())
    if not tied:
        j=np.searchsorted(s,s+2*radius)
        touches=np.any(s[j[j<len(s)]]==s[j<len(s)]+2*radius)
        if not touches:
            return fn(p,u,radius=radius,rho=rho)
    val,cut,info=fn(z[:n],z[n:],radius=radius,rho=rho)
    # dR at a kink is a convention. Retain the implementation's chosen branch,
    # then impose within-pool permutation equivariance. No second derivatives.
    if rho:
        raw,*_=fn(z[:n],z[n:],radius=radius,rho=0.)
        residual,=torch.autograd.grad(val-raw,z,allow_unused=False)
        r=residual.detach().cpu().numpy()
        r=np.r_[average_tied(a[:n],r[:n]),average_tied(a[n:],r[n:])]
    else:
        r=0.
    g=derivative(a[:n],a[n:],radius)+r
    y=val.detach()+(z-z.detach()).dot(torch.as_tensor(g,device=z.device,dtype=z.dtype))
    return y,cut,info

