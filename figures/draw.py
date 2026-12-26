"""Editable vector drawings for Figures 1–5. Use reproduce.py to build their inputs."""
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import colors as mc
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
import numpy as np
import pandas as pd
import json
palette={k:mc.XKCD_COLORS['xkcd:'+k] for k in ['cobalt blue','vermillion','emerald green','golden yellow']}
blue,red,green,gold=palette.values()
black,white=mc.to_hex('black'),mc.to_hex('white')
gray=mpl.colormaps['Greys']
def grey(v):return mc.to_hex(gray(v))
palette.update({str(v):grey(v) for v in [.15,.28,.4,.55,.73]})
palette.update(black=black,white=white,framework_blue=mc.to_hex('tab:blue'),framework_orange=mc.to_hex('tab:orange'))
def draw_all(destination, table_dir, family, resolution):
    global root, tables, dpi
    root, tables, dpi = destination, table_dir, resolution
    font = family
    (root/'palette.json').write_text(json.dumps(palette, indent=2), encoding='utf-8')
    mpl.rcParams.update({'font.family':font,'font.size':8.5,'axes.linewidth':.55,
    'pdf.fonttype':42,'ps.fonttype':42,'hatch.linewidth':.5,'text.color':black,
    'axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':2.3,'ytick.major.size':2.3,
    'xtick.major.width':.55,'ytick.major.width':.55,'axes.labelpad':2,
    'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold'})
    for build in (problem, framework, ranks, sensitivity, runtime):
        build()


def save(fig,k):
    fig.savefig(root/(k+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(root/(k+'.png'),dpi=dpi)
    plt.close(fig)
def canvas(w,h):
    fig=plt.figure(figsize=(w/72,h/72))
    a=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(0,h))
    a.axis('off')
    return fig,a
def text(a,x,y,s,size=8.5,b=False,c=black,ha='center',**kw):
    a.text(x,y,s,fontsize=size,fontweight='bold' if b else 'normal',color=c,ha=ha,va='center',**kw)
def line(a,x,y,clr=black,lw=.7,**kw):
    a.plot(x,y,color=clr,lw=lw,solid_capstyle='round',**kw)
def poly(a,v,fc=white,ec=black,lw=.7,**kw):
    a.add_patch(Polygon(v,closed=True,fc=fc,ec=ec,lw=lw,joinstyle='round',**kw))
def rect(a,x,y,w,h,fc=white,ec=black,lw=.6,**kw):
    a.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,**kw))
def book(a,x,y):
    for sign in (-1,1):
        def coords(pts):return [(x+sign*t,y+u) for t,u in pts]
        poly(a,coords([(0,-6.8),(1.8,-6),(7.7,-5.1),(7.7,5.5),(0,4.3)]),blue,blue,.55)
        poly(a,coords([(0,-4.9),(2.8,-3.9),(6.5,-3.7),(6.5,6),(3,5.9),(0,4.7)]),white,blue,.65)
        for i in [3.4,1.4,-.6,-2.6]:
            pts=coords([(1.3,i),(3.3,i+.57),(5.3,i+.77)])
            line(a,*zip(*pts),blue,.52)
def ad(a,x,y):
    def shape(pts,fc,lw=.72):poly(a,[(x+u,y+v) for u,v in pts],fc,black,lw)
    shape([(-5.7,-.4),(-2.6,-.4),(-1,-6),(-3.9,-6)],gold)
    shape([(-7,2),(-2,2.6),(-2,-2.6),(-7,-2)],red)
    shape([(-3,2.5),(5.9,6.6),(5.9,-5.2),(-3,-2.4)],red)
    line(a,[x+4,x+4],[y-4,y+5.2],white,1.25)
    for u in [-1,0,1]:
        line(a,[x+7.5,x+10],[y+.6+u*2.4,y+.6+u*3.8],red,.97)
def doc(a,x,y):
    poly(a,[(x-5.3,y+7),(x+1.6,y+7),(x+5.3,y+3.1),(x+5.3,y-7),(x-5.3,y-7)],white,grey(.73))
    line(a,[x+1.6,x+1.6,x+5.3],[y+7,y+3.1,y+3.1],grey(.73),.6)
    for i in [1.8,-.6,-3.0]:line(a,[x-3,x+3],[y+i]*2,grey(.55),.6)
# Figure 1. Coordinates are in points. Each icon consists entirely of paths.
def problem():
    f,a=canvas(251,71)
    text(a,29,64.3,'Task',9.2,True)
    text(a,121.5,64.3,'Posts labeled as technical',9.2,True)
    text(a,218,64.3,'Unlabeled',9.2,True)
    line(a,[1,250],[57,57],black,.85)
    line(a,[1,184.5],[29,29],grey(.55),.52)
    line(a,[1,250],[.85,.85],black,.85)
    line(a,[185,185],[57,.85],grey(.55),.52)
    for y,name,sub in [(43,'Standard PU','Correct labels'),(15,'Noisy PU','A labeling error')]:
        text(a,29,y+4.9,name,9,True)
        text(a,29,y-5.2,sub,8.1)
        book(a,68,y)
        text(a,79,y,'Bug fix',8.85,False,black,'left')
    book(a,124,43)
    text(a,136,43,'Tutorial',8.85,False,black,'left')
    rect(a,111,3.6,69,22.7,white,red,.9)
    rect(a,111,3.6,3.4,22.7,gold,black,.34,hatch='////')
    ad(a,126,15)
    text(a,141,15,'Sales ad',9.2,True,black,'left')
    for x in [202,218,234]:
        doc(a,x-2,38.5)
        doc(a,x,36.5)
    text(a,218,16.6,'Classes hidden',8.35)
    save(f,'problem')

# Figure 2 is computed independently from its illustrative scores.
def framework():
    from pi_diagram import diagram
    diagram(root, tables, dpi)


# Figure 3. The numeric rank positions are computed, not hand placed.
def ranks():
    table=pd.read_csv(tables/'ranks.csv',index_col=0)
    algs=table.columns
    formal=['Accuracy','Precision','F1','ROC-AUC','AP']
    fig=plt.figure(figsize=(7.1,1.96))
    cd=float((tables/'CD.txt').read_text())
    for k,arr in enumerate(table.values):
        left=[.168,.504,.001,.335,.669][k]
        ax=fig.add_axes([left,.511 if k<2 else .004,.33,.487])
        ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        ax.text(.012,.965,f'({chr(97+k)}) '+formal[k],va='top',fontsize=8.3,fontweight='bold')
        x=lambda z: .333+(z-1)*.056
        ax.plot([x(1),x(7)],[.65,.65],color='k',lw=.56)
        for a1 in range(1,8):
            ax.plot([x(a1),x(a1)],[.65,.69],color='k',lw=.55)
            ax.text(x(a1),.70,str(a1),ha='center',va='bottom',fontsize=6.6)
        ax.plot([.693,.693,.693+cd*.056,.693+cd*.056],[.822,.88,.88,.822],color='k',lw=.9)
        ax.text(.783,.80,f'CD {cd:.2f}',ha='center',va='top',fontsize=6.7)
        order=np.argsort(arr,kind='stable')
        for pos,t in enumerate(order):
            isleft=pos<4
            y=.54-.148*(pos if isleft else 6-pos)
            edge=.329 if isleft else .672
            val=arr[t]
            ax.plot([x(val),x(val),edge],[.65,y,y],color='k',lw=.53)
            txt=(algs[t]+'  '+f'{val:.2f}') if isleft else (f'{val:.2f}'+'  '+algs[t])
            ax.text(edge+(-.009 if isleft else .009),y,txt,va='center',ha='right' if isleft else 'left',
                    fontsize=6.82,fontweight='bold' if t==6 else 'normal')
    save(fig,'ranks')

# Figure 4. Use the order defined in reproduce.py for the six series.
def sensitivity():
    d=pd.read_csv(tables/'sensitivity.csv')
    fig,axes=plt.subplots(1,5,figsize=(7.13,1.66))
    fig.subplots_adjust(left=.051,bottom=.237,right=.995,top=.814,wspace=.136)
    keys=['rho','h','lr','wd','width']
    titles=['Strength','Half-width','Learning rate','Weight decay','Width']
    colors=[blue,red,green]
    markers=['o','D','s','v','^','X']
    for i,(ax,param) in enumerate(zip(axes,keys)):
        for j,((ds,rate),d1) in enumerate(d[d.param==param].groupby(['dataset','rate'],sort=False)):
            d1=d1.sort_values('value')
            xx=np.arange(len(d1))
            v=d1.f1.to_numpy()
            col=colors[j//2]
            name=['20News','Mushroom','Page Blocks'][j//2]+' '+str(rate)+'%'
            style=(0,(3.2,2.1)) if j%2 else '-'
            opts=dict(marker=markers[j],markersize=3.55 if j!=5 else 3.7,
                      markerfacecolor='white' if j%2 else col,markeredgecolor=black,mew=.46)
            # Stagger the visible markers where the Page Blocks curves nearly coincide.
            marks=None
            if j>=4:marks=[q for q in xx if q%2==j%2]
            if j in [0,3]: marks=[q for q in xx if q%2==j%2]
            ax.plot(xx,v,ls=style,lw=.9,color=col,label=name,markevery=marks,**opts)
        lab=[f'{v:g}'.lstrip('0') if 0<v<1 else f'{v:g}' for v in d1.value]
        if param=='lr': lab=['3e-4','1e-3','3e-3']
        if param=='wd': lab=['0','1e-4','1e-3']
        ax.set_xticks(xx,lab)
        ax.tick_params(axis='both',labelsize=7.55,pad=1)
        ax.set_xlim(-.17,len(xx)-.83)
        ax.set_ylim(58,100.5);ax.set_yticks([60,70,80,90,100])
        if i:ax.set_yticklabels([])
        else:ax.set_ylabel('Validation F1 (%)',fontsize=8.65,labelpad=1)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=grey(.28),lw=.34)
        ax.set_xlabel('('+chr(97+i)+') '+titles[i],labelpad=.8,fontsize=8.6)
    fig.text(.009,.934,'Original grid',fontsize=8.1,weight='bold',va='center')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=6,loc='upper center',frameon=False,fontsize=7.9,
               columnspacing=1.0,handletextpad=.28,handlelength=1.78,borderpad=.08,bbox_to_anchor=(.563,1.012))
    save(fig,'parameter')

# Figure 5. Median runtime and pointwise training quantiles.
def runtime():
    t=pd.read_csv(tables/'timing.csv')
    v=pd.read_csv(tables/'gain.csv')
    fig,axs=plt.subplots(1,2,figsize=(3.5,1.43))
    fig.subplots_adjust(left=.101,right=.963,top=.957,bottom=.351,wspace=.39)
    ax=axs[0]
    x = np.arange(len(t))
    ax.bar(x-.20,t.Original,width=.40,color=blue,edgecolor=black,lw=.45,label='Original')
    ax.bar(x+.20,t.Sym,width=.40,color=gold,edgecolor=black,lw=.45,hatch='////',label='Revised')
    ax.set_xlim(-.61,7.61)
    ax.set_ylim(0,69)
    ax.set_xticks(x,[str(n) for n in t.n],rotation=57,ha='right',rotation_mode='anchor')
    ax.set_yticks([0,20,40,60])
    ax.legend(loc='upper left',fontsize=7.2,frameon=False,handlelength=1.05,handleheight=.72,
              handletextpad=.35,borderaxespad=.05,borderpad=.12,labelspacing=.17)
    ax.set_ylabel('Time (ms)',fontsize=8.25,labelpad=1)
    ax.set_xlabel('(a) Training size',fontsize=8.1,labelpad=.5)
    ax=axs[1]
    ax.fill_between(v.epoch,v.q1,v.q3,facecolor=gold,edgecolor=black,lw=.36,hatch='///')
    ax.plot(v.epoch,v['median'],color=blue,lw=1.25)
    ax.set(xlim=(1,120),ylim=(0,.46),xticks=[1,40,80,120],yticks=[0,.2,.4])
    ax.set_xlabel('(b) Epoch, refit',fontsize=8.1,labelpad=3)
    ax.set_ylabel('Training gain',fontsize=8.2,labelpad=1)
    for a in axs:
        a.set_axisbelow(True)
        a.grid(axis='y',color=grey(.28),lw=.38)
        a.tick_params(axis='both',labelsize=7.2,pad=1)
    save(fig,'efficiency')
