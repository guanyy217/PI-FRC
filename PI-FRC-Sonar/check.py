"""The small numerical examples do not measure downstream performance."""
from fit import fit,predict,setup
from solver import fast
from reference import joint_reward
import torch,numpy as np
import envelope
def test():
    setup()
    r=np.random.default_rng(8);err=[];grad=[]
    for j in range(36):
        z=r.normal(size=18)
        if j%2:z=np.rint(z*2)*.5
        z[:7]+=.5;w=[.125,.25,.5,1.][j%4]
        a=np.r_[r.permutation(7),r.permutation(11)+7]
        q=torch.tensor(z,dtype=torch.float64,requires_grad=True)
        def op(v):
            x,y=v[:7],v[7:]
            return fast(x,y,radius=w,rho=.5)
        v,t,_=op(q)
        x,u,_=op(q[a])
        ref,cut,_=joint_reward(q[:7],q[7:],radius=w,rho=.5)
        g=torch.autograd.grad(v,q)[0];gp=torch.autograd.grad(x,q)[0]
        err.append(float(max(abs(v-ref),abs(t-cut),abs(v-x),abs(t-u)).detach()))
        grad.append(float(abs(g-gp).max()))
    assert max(err)<1e-10 and max(grad)<1e-10
    n=32
    p=r.normal(.3,1,(n,5));u=r.normal(0,1,(2*n,5));val=r.normal(0,1,(21,5))
    a=fit(p,u,seed=0,cfg={'epochs':5})
    b=fit(p,u,seed=0,cfg={'epochs':5})
    assert all(np.array_equal(a[k],b[k])for k in a)
    y=predict(a,val)
    assert len(y)==len(val)and np.isfinite(y).all() and np.ptp(y)>0
    print('Compiled:',bool(envelope.lib),'max value/cut error',max(err),'within-pool permutation gradient error',max(grad),'epoch',a['epoch'])
if __name__=='__main__':test()
