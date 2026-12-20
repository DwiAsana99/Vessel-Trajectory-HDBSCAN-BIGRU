import pandas as pd,numpy as np,json,glob
def dang(a):
    d=np.diff(a); return (d+180)%360-180
def feats(g):
    g=g.sort_values('message_timestamp')
    o=g[g['interp']=='ori'] if 'interp' in g else g
    if len(o)<5: o=g
    lat=g.latitude.values; lon=g.longitude.values
    x=(lon-lon[0])*111.32*np.cos(np.radians(lat.mean())); y=(lat-lat[0])*110.57
    seg=np.hypot(np.diff(x),np.diff(y)); path=seg.sum(); chord=np.hypot(x[-1],y[-1])
    dc=np.abs(dang(g.cog.values)); sog=g.sog.values
    return dict(n_orig=len(o),n_min=len(g),hours=len(g)/60,sog_mean=sog.mean(),sog_cv=sog.std()/max(sog.mean(),1e-6),
      path_km=path,straight=chord/max(path,1e-9),turn_deg=dc.sum(),turn_per_km=dc.sum()/max(path,1e-9),
      max_turn_min=dc.max(),frac_turning=(dc>1).mean(),lat_mean=lat.mean())
rows=[]
a=pd.read_parquet('cache_ais.parquet'); h=pd.read_parquet('heldout_all.parquet')
tg=set(pd.concat([pd.read_csv(f) for f in glob.glob('hasil_cepat/*.csv')+glob.glob('hasil_more*/*.csv')+glob.glob('hasil_extra/*.csv')],ignore_index=True).get('target',pd.Series()).unique()) if False else None
import os
print(a.columns.tolist())
allt=json.load(open('heldout_targets.json'))
for t in allt:
    r=feats(h[h.sub_traj==t]); r.update(target=t,set='held'); rows.append(r)
pd.DataFrame(rows).to_csv('feat_held.csv',index=False)
# main: all sub_traj in cache (867) -> save features for all
col='sub_traj' if 'sub_traj' in a else a.columns[0]
rows=[]
for t,g in a.groupby(col):
    r=feats(g); r.update(target=t,set='main'); rows.append(r)
pd.DataFrame(rows).to_csv('feat_main_all.csv',index=False); print(len(rows))
