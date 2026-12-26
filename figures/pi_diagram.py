"""Use a single toy score vector for all PI-FRC panels. Construction and areas do not depend on test data."""
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import to_rgb
blue='tab:blue';orange='tab:orange';black='#161616';grey='#606060';grid='#bdbdbd'
def mix(c,n):
    return tuple(n*np.array(to_rgb(c))+(1-n)*np.ones(3))
def canvas(w,h):
    fig=plt.figure(figsize=(w/72,h/72),dpi=150)
    a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,w),ylim=(h,0));a.axis('off')
    return fig,a
def label(a,x,y,s,sz=8.5,ha='center',bold=False,c=black,**kw):
    return a.text(x,y,s,fontsize=sz,ha=ha,va='center',color=c,weight='bold' if bold else 'normal',**kw)
def rule(a,x,y,r,s,c=grid,lw=.5,ls='-',z=2):
    a.plot([x,r],[y,s],color=c,lw=lw,linestyle=ls,solid_capstyle='butt',dash_capstyle='butt',zorder=z)
def box(a,x,y,w,h,face='none',edge='none',lw=.65,z=1):
    a.add_patch(Rectangle((x,y),w,h,facecolor=face,edgecolor=edge,lw=lw,zorder=z))
def arrow(a,x,y,u,v,c=black,ms=7,lw=.8):
    a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=ms,shrinkA=0,shrinkB=0,linewidth=lw,color=c,zorder=3))

import json

def data(code='UUUUUUPPPPPUUUUPPPPP',h=2.):
    n=len(code)
    z=np.arange(n,dtype=float)+.5
    P=np.array(list(code))=='P'
    assert P.sum()==n-P.sum()
    p=z[P];u=z[~P];cand=(z[1:]+z[:-1])/2
    def pair(a,b):return (a+b)/2,b-a
    q,d=pair(np.r_[0,P.cumsum()/len(p)],np.r_[0,(~P).cumsum()/len(u)])
    t=np.unique(np.r_[z-h,z+h,cand])
    cdf=lambda y:np.clip((t[:,None]-y+h)/(2*h),0,1).mean(1)
    r,e=pair(cdf(p),cdf(u))
    index=np.searchsorted(t,cand)
    cap=np.minimum(d[1:-1],e[index])
    def sweep(q,d,k,limit):
        def path(x,y):
            a,b=y[:-1],y[1:]
            l=np.maximum(0,np.minimum(np.minimum.accumulate(a),limit))
            turn=np.divide(l-a,b-a,out=np.zeros_like(a),where=b!=a).clip(0,1)
            pts=np.stack([x[:-1],x[:-1]+turn*np.diff(x),x[1:]],axis=1)
            hts=np.stack([a,a+turn*(b-a),b],axis=1)
            rem=np.maximum(hts-l[:,None],0)
            cost=(abs(np.diff(pts,axis=1))*(rem[:,1:]+rem[:,:-1])*.5).sum()
            return cost,(pts.ravel(),hts.ravel(),(hts-rem).ravel())
        la,l=path(q[:k+1][::-1],d[:k+1][::-1]);ra,v=path(q[k:],d[k:])
        return la+ra,tuple(np.r_[a[::-1],b]for a,b in zip(l,v))
    direct=[sweep(q,d,i+1,c) for i,c in enumerate(cap)]
    smooth=[sweep(r,e,index[i],c)for i,c in enumerate(cap)]
    costs=np.array([a[0]+b[0] for a,b in zip(direct,smooth)])
    opt=np.flatnonzero(costs<=costs.min()+2.e-13)
    j=int(opt[cap[opt]>=cap[opt].max()-1.e-13][0])
    x,y,b=direct[j][1]
    assert abs(np.trapezoid(y-b,x)-direct[j][0])<1.e-12
    assert np.all(y>=-1.e-12) and np.all(b>=-1e-12)
    return dict(group=code,half_width=h,scores=z.tolist(),candidate=cand.tolist(),selected=float(cand[j]),cap=float(cap[j]),
         raw=d.tolist(),common_mass=q.tolist(),noisy=e.tolist(),smoothed_score=t.tolist(),smoothed_mass=r.tolist(),mass=x.tolist(),top=y.tolist(),kept=b.tolist(),cost=costs.tolist(),chosen_index=j,
         raw_removed=float(direct[j][0]),smooth_removed=float(smooth[j][0]),cap_values=cap.tolist(), d0_at_cut=d[1:-1].tolist(), dh_at_cut=e[index].tolist(),
         direct_costs=[float(v[0]) for v in direct], smooth_costs=[float(v[0]) for v in smooth], cap_cut=float(cand[np.flatnonzero(cap>=cap.max()-1e-13)[0]]))
def diagram(dest, tables, dpi):
    # Isolate the rc settings of this figure from the remaining four.
    family = mpl.rcParams['font.family']
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update({'font.family':family, 'font.size':8.5, 'mathtext.fontset':'stix',
                            'pdf.fonttype':42, 'ps.fonttype':42, 'axes.unicode_minus':True})
        render(dest, tables, dpi)

def render(dest, tables, dpi):
    a=data()
    j=a['chosen_index']
    cut=a['selected']
    qm=a['common_mass'][j+1]
    assert abs(a['cost'][j]-a['raw_removed']-a['smooth_removed'])<1e-12
    print('Teaching example: cut', cut, 'pooled mass',qm, 'cap',a['cap'])
    (tables/'illustration.json').write_text(json.dumps(a,indent=1,allow_nan=False),encoding='utf8')
    pd.DataFrame(dict(score=a['scores'],group=list(a['group']))).to_csv(tables/'illustration_input.csv',index=False)
    pd.DataFrame(dict(threshold=a['candidate'],mass=a['common_mass'][1:-1],raw=a['d0_at_cut'],
                      smoothed=a['dh_at_cut'],cap=a['cap_values'],removed_raw=a['direct_costs'],
                      removed_smoothed=a['smooth_costs'],total=a['cost'])).to_csv(
                          tables/'illustration_cuts.csv',index=False)
    pd.DataFrame(dict(mass=a['mass'],raw=a['top'],kept=a['kept'])).to_csv(
        tables/'illustration_area.csv',index=False)
    pd.DataFrame(dict(threshold=a['smoothed_score'],mass=a['smoothed_mass'],gap=a['noisy'])).to_csv(
        tables/'illustration_smoothed.csv',index=False)
    f,s=canvas(510,127)
    for x in [114,252,389]:
        rule(s,x,0,x,125,grid,.56,(0,(1.4,2.2)))
    panels=[(12,106),(139,245),(277,382),(414,505)]
    titles=['(a) Training scores','(b) Separation','(c) Raw area','(d) Cut selection']
    for j,(l,r)in enumerate(panels):
        label(s,(l+r)/2-3*(j>0),7,titles[j],10.5,bold=True)
        rule(s,l,96,r,96,black,.7)
        hi=1 if j==2 else 20
        def xc(x):return l+(r-l)*np.array(x)/hi
        def yc(y):return 96-58*np.array(y)/(.6 if j!=3 else .45)
        for t in ([0,.5,1]if j==2 else [0,10,20]):
            rule(s,xc(t),96,xc(t),98.7,black,.6)
            label(s,xc(t)-1*(t==20),105,f'{t:g}',8.5)
        label(s,(l+r)/2-3*(j>0),119,[r'Score $z$',r'Threshold $t$',r'Pooled mass $M_0$',r'Candidate cut $c$'][j],9.2)
        if j>0:
            rule(s,l,34,l,96,black,.67)
            for t in ([0,.3,.6]if j!=3 else [0,.2,.4]):
                label(s,l-4,yc(t),f'{t:g}',8.2,'right')
                rule(s,l-2.2,yc(t),l,yc(t),black,.6)
                if t:rule(s,l,yc(t),r,yc(t),'#d6d6d6',.42,z=0)
            rule(s,xc(qm if j==2 else cut),43 if j==3 else 33,xc(qm if j==2 else cut),96,black,.8,(0,(1.4,1.8)),z=6)
        if j==0:
            label(s,(l+r)/2,23,rf"{len(a['scores'])//2} per group, $h={a['half_width']:g}$",9)
            for c,y,txt,col in [('P',55,'P',blue),('U',84,'U',black)]:
                label(s,l-3,y-5,txt,9.5,'right',True)
                rule(s,l,y,r,y,grey,.5)
                for g,t in zip(a['group'],a['scores']):
                    if g==c:rule(s,xc(t),y-12,xc(t),y,col,1.55)
            rule(s,xc(cut),34,xc(cut),96,black,.8,(0,(1.3,1.8)))
        if j==1:
            rule(s,l+1,23,l+16,23,blue,1.45)
            label(s,l+20,23,r'Raw $D_0$',9,'left')
            rule(s,l+51,23,l+64,23,orange,1.5,(0,(3,1.5)))
            label(s,l+66,23,r'Smooth $D_h$',9,'left')
            s.step(xc([0]+a['scores']+[20]),yc(a['raw']+[0]),where='post',color=blue,lw=1.25)
            xx=np.array(a['smoothed_score']);yy=np.array(a['noisy'])
            sel=(xx>0)&(xx<20)
            s.plot(xc(np.r_[0,xx[sel],20]),yc(np.r_[np.interp(0,xx,yy),yy[sel],np.interp(20,xx,yy)]),lw=1.35,linestyle=(0,(3,1.3)),color=orange)
            s.scatter([xc(cut)]*2,[yc(a['d0_at_cut'][a['chosen_index']]),yc(a['dh_at_cut'][a['chosen_index']])],s=18,facecolors=[blue,orange],edgecolors=black,linewidth=.5,zorder=7)
        if j==2:
            box(s,l+1,19,10,7,mix(blue,.55),black,.55)
            label(s,l+15,23,'Kept',9,'left')
            s.add_patch(Rectangle((l+46,19),10,7,hatch='///',facecolor=mix(orange,.44),edgecolor=black,lw=.5))
            label(s,l+60,23,'Removed',9,'left')
            x=xc(a['mass']);v=yc(a['top']);b=yc(a['kept'])
            s.fill_between(x,b,96,color=mix(blue,.55),lw=0)
            s.fill_between(x,b,v,facecolor=mix(orange,.44),hatch='///',edgecolor=black,linewidth=.35)
            s.plot(x,v,lw=.9,c=black);s.plot(x,b,lw=1,c=blue)
            label(s,xc(.54),yc(.40),'Dip',8.9)
            arrow(s,xc(.54),yc(.345),xc(.55),yc(.115),black,6.2,.8)
        if j==3:
            label(s,(l+r)/2,23,r'Removal $R_0+R_h$',9.3)
            x=xc(a['candidate']);v=yc(a['cost'])
            s.plot(x,v,lw=.85,color=black,marker='o',ms=3.2,mfc='white',mew=.65)
            t=a['chosen_index']
            s.scatter(x[t],v[t],s=28,facecolors=orange,edgecolors=black,linewidth=.65,zorder=7)
            label(s,xc(cut),35,rf'$c^*={cut:g}$',10.3)
    f.savefig(dest/'framework.pdf',facecolor='white',metadata=dict(CreationDate=None, ModDate=None, Title='PI-FRC | framework'))
    f.savefig(dest/'framework.png',facecolor='white',dpi=dpi)
    plt.close(f)
