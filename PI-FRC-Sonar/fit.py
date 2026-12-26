"""Fit only on P and U. When provided, a separate clean validation split chooses the epoch."""
from solver import train,score_model,auc2,VectorMLP
import torch
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
DEFAULT=dict(width=32,rho=.5,h=.25,wd=.0001,lr=.001,epochs=120)
def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
def cpu_matrix(x,d=None):
    z=torch.as_tensor(x,dtype=torch.float32,device='cpu')
    if z.ndim!=2 or not len(z)or not torch.isfinite(z).all()or not z.shape[1]or (d is not None and z.shape[1]!=d):
        raise ValueError('Provide a nonempty finite feature matrix of the correct width')
    return z
def fit(p,u,seed=0,cfg=None,validation=None):
    if type(seed)!=int or seed not in range(5):raise ValueError('Use the original split index, 0 to 4')
    c=DEFAULT.copy()
    if cfg:
        if not set(cfg)<=set(DEFAULT):raise ValueError('Unexpected configuration field')
        c.update(cfg)
    if not (c['h']>0 and c['lr']>0 and c['wd']>=0 and c['epochs']>0 and c['width']>0 and 0<=c['rho']<=1):
        raise ValueError('Invalid model settings')
    p=cpu_matrix(p);u=cpu_matrix(u,p.shape[1])
    if validation is not None:
        x,y=validation;x=cpu_matrix(x,p.shape[1]);y=np.asarray(y).reshape(-1)
        if len(x)!=len(y)or set(np.unique(y))!={0,1}:raise ValueError('A separate binary validation set is required')
    best=-1;saved=None
    for i,(net,cut,_)in enumerate(train(p,u,seed,c),1):
        if validation is None:
            if i!=c['epochs']:continue
            a=0
        else:a=auc2(y,score_model(net,x,cut).clip(1.e-7,1-1.e-7))
        if a>best:
            best=a
            saved={k:t.detach().numpy().copy()for k,t in net.state_dict().items()}
            saved.update(cut=np.asarray(cut),epoch=np.asarray(i),seed=np.asarray(seed),selection=np.asarray('clean-validation' if validation is not None else 'last'))
    if saved is None:raise ValueError('No checkpoint')
    return saved
def predict(weights,x):
    h,d=weights['hidden.weight'].shape
    x=cpu_matrix(x,d)
    net=VectorMLP(d,h)
    net.load_state_dict({name:torch.from_numpy(weights[name])for name in net.state_dict()})
    return score_model(net,x,float(weights['cut']))
def main():
    args=ArgumentParser()
    args.add_argument('mode',choices=['train','predict'])
    args.add_argument('data',type=Path)
    args.add_argument('weights',type=Path)
    args.add_argument('--validation',type=Path)
    args.add_argument('--seed',type=int,choices=list(range(5)),default=0)
    args.add_argument('--prediction',type=Path)
    args.add_argument('--uncorrected',action='store_true',help='Remove the training correction only (rho=0).')
    opt=args.parse_args();setup()
    with np.load(opt.data,allow_pickle=False)as z:
        if opt.mode=='train':
            if set(z.files)!={'P','U'}or opt.prediction:args.error('Only P and U belong in the training packet')
            val=None
            if opt.validation:
                with np.load(opt.validation,allow_pickle=False)as v:
                    if set(v.files)!={'X','y'}:args.error('Validation needs X and y')
                    val=(v['X'],v['y'])
            data=fit(z['P'],z['U'],opt.seed,{'rho':0.}if opt.uncorrected else None,val)
            with opt.weights.open('xb')as h:np.savez(h,**data)
            print('Saved',data['selection'],'epoch',data['epoch'],'cut',data['cut'])
        else:
            if set(z.files)!={'X'}or opt.validation or opt.uncorrected or not opt.prediction:args.error('Predict with X and --prediction only')
            with np.load(opt.weights,allow_pickle=False)as v:q=predict(v,z['X'])
            with opt.prediction.open('xb')as h:np.savez(h,probability=q,decision=q>=.5)
            print('rows',len(q))
if __name__=='__main__':main()
