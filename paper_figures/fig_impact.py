import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ct=pd.read_csv('cluster_table.csv'); H=pd.read_csv('homog.csv').drop_duplicates('target')
ais=pd.read_parquet('/home/claude/pl/cache_ais.parquet',columns=['sub_traj','latitude','longitude','interp'])
ais=ais[ais.interp=='ori']
c=ct[ct.hdbscan>=0].copy()
def grp(r):
    L,R=r.left_score,r.right_score
    if L==0 and R==0: return 'Straight (L = R = 0)'
    if L>=5 and R<=1: return 'Dominant left turns'
    if R>=5 and L<=1: return 'Dominant right turns'
    if L>=5 and R>=5: return 'Winding (L, R ≥ 5)'
    return None
c['g']=c.apply(grp,axis=1)
cols={'Straight (L = R = 0)':'#4C78A8','Dominant left turns':'#E45756','Dominant right turns':'#54A24B','Winding (L, R ≥ 5)':'#B279A2'}
rng=np.random.default_rng(3)
from matplotlib.gridspec import GridSpec
fig=plt.figure(figsize=(7.4,3.7)); gs=GridSpec(2,4,figure=fig,width_ratios=[1,1,0.12,2.1],wspace=0.35,hspace=0.45)
cnt={}
for k,(g,col) in enumerate(cols.items()):
    a=fig.add_subplot(gs[k//2,k%2]); s_=c[c.g==g]; cnt[g]=(len(s_),s_.hdbscan.nunique())
    for st in s_.sample(min(12,len(s_)),random_state=3).sub_traj:
        t=ais[ais.sub_traj==st]; a.plot(t.longitude,t.latitude,color=col,lw=0.8,alpha=0.85)
    a.set_xlim(114.5,116.55); a.set_ylim(-9.85,-7.3)
    a.set_title(f'{g}\n{cnt[g][0]} sub-traj., {cnt[g][1]} cluster'+('s' if cnt[g][1]>1 else ''),fontsize=6.3,pad=2)
    a.tick_params(labelsize=5.5)
    if k%2==0: a.set_ylabel('Lat (°)',fontsize=6)
    if k//2==1: a.set_xlabel('Lon (°E)',fontsize=6)
fig.text(0.02,0.965,'Behavior groups found by HDBSCAN (12 sampled sub-trajectories per group)',fontsize=8,va='top')
b=fig.add_subplot(gs[:,3])
b.axhline(0,color='k',lw=0.8); b.axvline(4.0,color='gray',ls='--',lw=0.8)
y1=H.d5.clip(-70,70); y2=H.e5.clip(-70,70)
b.scatter(np.log10(H.pts),y1,s=26,color='#E45756',label='vs random subset of equal size',zorder=3)
b.scatter(np.log10(H.pts),y2,s=28,facecolors='none',edgecolors='#4C78A8',marker='D',label='vs full DBSCAN pool',zorder=3)
b.set_ylim(-72,72); b.set_xlim(3.2,4.72)
b.set_xlabel('Training points in the HDBSCAN cluster (log$_{10}$)',fontsize=7); b.set_ylabel('RMSE change of HDBSCAN + BiGRU at 5 min (%)',fontsize=7)
b.tick_params(labelsize=6)
b.text(4.02,66,'10,000 points',fontsize=6,va='top')
b.text(3.22,-69,'HDBSCAN better',fontsize=6.5,va='bottom'); b.text(3.22,62,'HDBSCAN worse',fontsize=6.5,va='top')
b.legend(fontsize=6,loc='lower right')
b.set_title('Homogeneity versus data size (17 targets)',fontsize=8,loc='left')
fig.subplots_adjust(top=0.82,bottom=0.16,left=0.06,right=0.98)
fig.canvas.draw(); r=fig.canvas.get_renderer(); inv=fig.transFigure.inverted()
bbA=[x.get_tightbbox(r).transformed(inv) for x in fig.axes[:4]]; x0=min(q.x0 for q in bbA); x1=max(q.x1 for q in bbA); yA=min(q.y0 for q in bbA)
fig.text((x0+x1)/2,yA-0.03,'(A)',ha='center',va='top',fontsize=9,fontweight='bold')
bb=b.get_tightbbox(r).transformed(inv); pb=b.get_position()
fig.text((pb.x0+pb.x1)/2,bb.y0-0.03,'(B)',ha='center',va='top',fontsize=9,fontweight='bold')
fig.savefig('figs/fig17_hdbscan_impact.png',dpi=220,bbox_inches='tight',pad_inches=0.05)
print(cnt)
