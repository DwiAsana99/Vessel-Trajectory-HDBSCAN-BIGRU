import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import hdbscan
from sklearn.cluster import DBSCAN
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200,'savefig.dpi':200})
C={'h':'#c0392b','d':'#1f77b4','r':'#7f8c8d','cv':'#27ae60','k':'#8e44ad','p':'#e67e22'}
def under(fig,axes=None):
    axes=axes or []
    if not axes:
        seen=[]
        for a in fig.axes:
            q=tuple(round(v,3) for v in a.get_position().bounds)
            if q not in seen: seen.append(q); axes.append(a)
    fig.canvas.draw(); r=fig.canvas.get_renderer(); inv=fig.transFigure.inverted()
    for k,a in enumerate(axes):
        bb=a.get_tightbbox(r).transformed(inv); p=a.get_position()
        fig.text((p.x0+p.x1)/2,bb.y0-0.025,'(%s)'%'ABCDEFGH'[k],ha='center',va='top',fontsize=9,fontweight='bold')
def save(fig,name):
    if len(fig.axes)>1: under(fig)
    fig.savefig('figs/'+name,bbox_inches='tight',pad_inches=0.05); plt.close(fig)
def figsize(w,ratio): return (w,w/ratio)
# ---- Fig 7
s=pd.read_csv('/home/claude/pl/sweep_ms.csv')
fig,ax=plt.subplots(1,2,figsize=figsize(8,2.19))
a=ax[0]; a.plot(s.ms,s.sc_excl,'o-',color=C['d'],ms=3,label='SC (noise excluded)'); a.plot(s.ms,s.sc_all,'s-',color=C['h'],ms=3,label='SC (noise as a group)')
a.set_xlabel('min_samples'); a.set_ylabel('Silhouette Coefficient'); a.legend(fontsize=7,frameon=False)
b=ax[1]; b.plot(s.ms,s.dbi_excl,'o-',color=C['d'],ms=3,label='DBI (noise excluded)'); b.plot(s.ms,s.dbi_all,'s-',color=C['h'],ms=3,label='DBI (noise as a group)')
b.set_xlabel('min_samples'); b.set_ylabel('Davies–Bouldin Index')
b2=b.twinx(); b2.plot(s.ms,s.noise*100,'--',color='k',lw=1,label='Noise (%)'); b2.set_ylabel('Noise fraction (%)'); b2.spines['right'].set_visible(True)
h1,l1=b.get_legend_handles_labels(); h2,l2=b2.get_legend_handles_labels(); b.legend(h1+h2,l1+l2,fontsize=7,frameon=False,loc='upper left')
save(fig,'fig07.png')
# ---- Fig 8
f=pd.read_csv('features.csv'); X=StandardScaler().fit_transform(f[['left_score','right_score']].values)
hl=hdbscan.HDBSCAN(min_cluster_size=5,min_samples=2).fit_predict(X); dl=DBSCAN(eps=0.43,min_samples=15).fit_predict(X)
print('hdb clusters',len(set(hl))-(1 if -1 in hl else 0),(hl==-1).mean(),'db',len(set(dl))-(1 if -1 in dl else 0),(dl==-1).mean())
fig,ax=plt.subplots(1,2,figsize=figsize(9,3.04))
cm=plt.get_cmap('tab20')
for k,(lab,ttl) in enumerate([(hl,'HDBSCAN'),(dl,'DBSCAN')]):
    a=ax[k]; n=lab==-1
    a.scatter(f.left_score[n],f.right_score[n],s=6,c='#bbbbbb',label='Noise')
    for c in sorted(set(lab)-{-1}): m=lab==c; a.scatter(f.left_score[m],f.right_score[m],s=8,color=cm(c%20))
    a.set_xscale('symlog',linthresh=10); a.set_yscale('symlog',linthresh=10)
    a.set_xlabel('Left-turn score $S_L$'); a.set_ylabel('Right-turn score $S_R$'); a.set_title(ttl,fontsize=9)
    a.text(0.97,0.03,f'{len(set(lab))-(1 if -1 in lab else 0)} cluster(s); noise {n.mean()*100:.1f}%',transform=a.transAxes,ha='right',fontsize=7)
save(fig,'fig08.png')
# ---- Fig 9
k=np.sort(np.load('/home/claude/pl/kdist.npy')); fig,a=plt.subplots(figsize=figsize(5.5,1.95))
a.plot(k,color=C['d']); a.axhline(0.43,color=C['h'],ls='--',lw=1); a.text(len(k)*0.02,0.45,'ε = 0.43',color=C['h'],fontsize=8)
a.set_xlabel('Sub-trajectories sorted by k-distance'); a.set_ylabel('k-distance (standardized units)'); save(fig,'fig09.png')
# ---- Fig 10-14
def hav(p,t):
    R=6371008.8; la1,lo1,la2,lo2=map(np.radians,[p[:,0],p[:,1],t[:,0],t[:,1]]); a=np.sin((la2-la1)/2)**2+np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2; return 2*R*np.arcsin(np.sqrt(a))
T=['235112622-2','538006124-3','525023188-4','477229700-2','525121010-3']; outn=['fig11_pred_235112622-2.png','fig12_pred_538006124-3.png','fig13_pred_525023188-4.png','fig14_pred_477229700-2.png','fig15_pred_525121010-3.png']
for t,o in zip(T,outn):
    z={m:np.load(f'preds/delta_{t}_{m}_bigru_h1.npz',allow_pickle=True) for m in ['hdbscan','dbscan','random']}
    zh=z['hdbscan']; full=zh['full']; cut=int(zh['cut']); tr=zh['true']; ori=zh['interp']=='ori'
    fig,ax=plt.subplots(1,2,figsize=figsize(8.5,1.98),gridspec_kw={'width_ratios':[1,1.1]})
    a=ax[0]; a.plot(full[:cut,1],full[:cut,0],color='#cccccc',lw=1.2,label='History (context)'); a.plot(tr[:,1],tr[:,0],color='#1f77b4',lw=1.5,label='Actual (test)')
    a.plot(zh['pred'][:,1],zh['pred'][:,0],color=C['h'],lw=1,ls='--',label='HDBSCAN + BiGRU'); a.plot(zh['cv'][:,1],zh['cv'][:,0],color=C['cv'],lw=1,ls=':',label='Constant velocity')
    a.set_xlim(tr[:,1].min()-0.5*np.ptp(tr[:,1])-0.01,tr[:,1].max()+0.5*np.ptp(tr[:,1])+0.01); a.set_ylim(tr[:,0].min()-0.5*np.ptp(tr[:,0])-0.01,tr[:,0].max()+0.5*np.ptp(tr[:,0])+0.01)
    a.set_xlabel('Longitude (°E)'); a.set_ylabel('Latitude (°)'); a.legend(fontsize=6,frameon=False)
    b=ax[1]; x=np.arange(ori.sum())
    for key,lab,c in [('hdbscan','HDBSCAN + BiGRU',C['h']),('dbscan','DBSCAN + BiGRU',C['d']),('random','Random subset + BiGRU',C['r'])]:
        e=hav(z[key]['pred'][ori],z[key]['true'][ori]); b.plot(x,e,color=c,lw=1,label=f'{lab} (RMSE {np.sqrt(np.mean(e**2)):.0f} m)')
    e=hav(zh['cv'][ori],tr[ori]); b.plot(x,e,color=C['cv'],lw=1,ls=':',label=f'Constant velocity (RMSE {np.sqrt(np.mean(e**2)):.0f} m)')
    b.set_xlabel('Test step (original reports)'); b.set_ylabel('Position error (m)'); b.legend(fontsize=6,frameon=False)
    save(fig,o)
# ---- Fig 16 (Fig. 15)
import os
m=pd.read_csv('main.csv'); o=pd.read_csv('more.csv'); d=pd.concat([m,o]+([pd.read_csv('more2.csv')] if os.path.exists('more2.csv') else [])); d=d[d.predict_mode=='delta']
d['m']=np.where(d.method.isin(['persistence','constant_velocity','kalman_cv']),d.method,d.method+'|'+d['mode'])
pt=d.groupby(['horizon','target','m']).rmse_m.mean().reset_index()
order=[('persistence','Persistence',C['p']),('constant_velocity','Const. velocity',C['cv']),('kalman_cv','Kalman CV',C['k']),('bigru|hdbscan','HDBSCAN\n+ BiGRU',C['h']),('bigru|dbscan','DBSCAN\n+ BiGRU',C['d']),('bigru|random','Random\n+ BiGRU',C['r']),('lstm|hdbscan','HDBSCAN\n+ LSTM','#e8a09a'),('lstm|dbscan','DBSCAN\n+ LSTM','#9ec5e8'),('lstm|random','Random\n+ LSTM','#c8cfd0')]
fig,ax=plt.subplots(1,2,figsize=figsize(8.5,1.67))
rng=np.random.default_rng(0)
for a,h,t in zip(ax,[1,5],['1 min horizon','5 min horizon']):
    W=pt[pt.horizon==h].pivot(index='target',columns='m',values='rmse_m')
    for i,(k,lab,c) in enumerate(order):
        v=W[k].dropna().values; bs=[rng.choice(v,len(v)).mean() for _ in range(2000)]; lo,hi=np.percentile(bs,[2.5,97.5])
        a.bar(i,v.mean(),color=c,yerr=[[v.mean()-lo],[hi-v.mean()]],capsize=2,error_kw={'lw':0.8})
    a.set_xticks(range(len(order))); a.set_xticklabels([x[1] for x in order],fontsize=5.5,rotation=45,ha='right'); a.set_ylabel('Mean RMSE (m)'); a.set_title(t,fontsize=9)
    a.set_ylim(0,None)
save(fig,'fig16_error_bars.png')

from PIL import Image
tg={'fig07.png':2.19,'fig08.png':3.04,'fig09.png':1.95,'fig11_pred_235112622-2.png':1.98,'fig12_pred_538006124-3.png':1.98,'fig13_pred_525023188-4.png':1.98,'fig14_pred_477229700-2.png':1.98,'fig15_pred_525121010-3.png':1.98,'fig16_error_bars.png':1.67}
for f,r in tg.items():
    im=Image.open('figs/'+f).convert('RGB'); w,h=im.size
    if w/h<r: W,H=int(round(h*r)),h
    else: W,H=w,int(round(w/r))
    c=Image.new('RGB',(W,H),'white'); c.paste(im,((W-w)//2,(H-h)//2)); c.save('figs/'+f)
