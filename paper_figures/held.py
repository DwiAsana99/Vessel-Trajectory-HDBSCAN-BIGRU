import pandas as pd,numpy as np,json
from scipy import stats
d=pd.read_csv('held.csv'); ta=pd.read_csv('ta_held.csv').set_index('target')
d=d[d.predict_mode=='delta'].copy()
d['m']=np.where(d.method.isin(['persistence','constant_velocity','kalman_cv']),d.method,d.method+'|'+d['mode'])
pt=d.groupby(['horizon','target','m']).rmse_m.mean().reset_index().rename(columns={'rmse_m':'rmse'})
def ci(v):
    rng=np.random.default_rng(0); bs=[rng.choice(v,len(v)).mean() for _ in range(5000)]; return np.percentile(bs,[2.5,97.5])
out={'n':int(pt.target.nunique())}
W1=pt[pt.horizon==1].pivot(index='target',columns='m',values='rmse'); W5=pt[pt.horizon==5].pivot(index='target',columns='m',values='rmse')
ok=[t for t in W1.index if t in W5.index and W1.loc[t].notna().all() and W5.loc[t].notna().all()]
out['n']=len(ok)
rows=[];pr=[]
cfg=[('persistence','Persistence'),('constant_velocity','Constant velocity'),('kalman_cv','Kalman filter (CV)'),('bigru|hdbscan','HDBSCAN + BiGRU'),('bigru|dbscan','DBSCAN + BiGRU'),('bigru|random','Random subset + BiGRU')]
for h,W in [(1,W1),(5,W5)]:
    W=W.loc[ok]
    for k,l in cfg: rows.append([h,l,round(float(W[k].mean()),0),round(float(W[k].std()),0)])
    for a,b,l in [('bigru|hdbscan','kalman_cv','HDBSCAN + BiGRU vs Kalman'),('bigru|dbscan','kalman_cv','DBSCAN + BiGRU vs Kalman'),('bigru|hdbscan','bigru|dbscan','HDBSCAN vs DBSCAN (BiGRU)'),('bigru|hdbscan','bigru|random','HDBSCAN vs random subset (BiGRU)')]:
        r=((W[a]/W[b]-1)*100).values; lo,hi=ci(r); p=stats.wilcoxon(W[a],W[b]).pvalue if len(W)>=6 else float('nan')
        pr.append([h,l,len(W),round(float(r.mean()),1),f'[{lo:.1f}, {hi:.1f}]',None if np.isnan(p) else round(float(p),3),int((W[a]<W[b]).sum())])
out['t12']=rows; out['t13']=pr
# per target table h=1
pt1=[]
for t in ok:
    r=ta.loc[t]; pt1.append([t,int(r.n_points),round(float(r.left_full),1),round(float(r.right_full),1),int(r.hdbscan_train_points),round(float(W1.loc[t,'kalman_cv']),1),round(float(W1.loc[t,'bigru|hdbscan']),1),round(float(W1.loc[t,'bigru|dbscan']),1),round(float(W1.loc[t,'bigru|random']),1)])
out['t14']=pt1
json.dump(out,open('held.json','w'),default=float)
print(out['n']); [print(r) for r in pr]; [print(r) for r in rows]
