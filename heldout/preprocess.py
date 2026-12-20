import pandas as pd,numpy as np
from scipy.interpolate import CubicHermiteSpline
d=pd.read_parquet('raw_heldout.parquet')
log=[('raw rows (Class A, bbox, unseen vessels)',len(d),d.mmsi.nunique())]
d=d.drop(columns='msg_type'); d['cog']=d.cog.astype(float); d['sog']=d.sog.astype(float)
d['message_timestamp']=pd.to_datetime(d.message_timestamp).dt.tz_localize(None)
d=d.drop_duplicates(['mmsi','message_timestamp']); log.append(('after duplicates',len(d),d.mmsi.nunique()))
d=d[(d.sog>0)&(d.cog>=0)&(d.cog<=360)]; log.append(('after SOG>0 and COG in [0,360]',len(d),d.mmsi.nunique()))
d=d.sort_values(['mmsi','message_timestamp']).reset_index(drop=True)
R=6371000.0
def hav(la1,lo1,la2,lo2):
    p=np.pi/180;a=np.sin((la2-la1)*p/2)**2+np.cos(la1*p)*np.cos(la2*p)*np.sin((lo2-lo1)*p/2)**2
    return 2*R*np.arcsin(np.sqrt(a))
# abrupt jump rule: within <10 s but >500 m
g=d.groupby('mmsi'); dt=g.message_timestamp.diff().dt.total_seconds()
dist=hav(g.latitude.shift(),g.longitude.shift(),d.latitude,d.longitude)
bad=(dt<10)&(dist>500); d=d[~bad].reset_index(drop=True); log.append(('after abrupt-jump rule (<10 s, >500 m)',len(d),d.mmsi.nunique()))
# split at >60 min gap
dt=d.groupby('mmsi').message_timestamp.diff().dt.total_seconds()
new=(dt.isna())|(dt>3600); d['seg']=new.cumsum()
cnt=d.groupby('seg').size(); keep=cnt[cnt>=100].index; d=d[d.seg.isin(keep)].copy()
log.append(('after 60 min split and >=100 reports',len(d),d.mmsi.nunique()))
rows=[]; k={}
for seg,s in d.groupby('seg'):
    m=int(s.mmsi.iloc[0]); k[m]=k.get(m,0)+1; name=f'H{m}-{k[m]}'
    s=s.sort_values('message_timestamp'); t=(s.message_timestamp-s.message_timestamp.iloc[0]).dt.total_seconds().to_numpy()
    la=s.latitude.to_numpy(); lo=s.longitude.to_numpy(); cog=s.cog.to_numpy(); sog=s.sog.to_numpy()
    # velocities deg/s from sog (knots) and cog
    v=sog*0.514444; th=np.deg2rad(cog)
    vla=v*np.cos(th)/111320.0; vlo=v*np.sin(th)/(111320.0*np.cos(np.deg2rad(la)))
    out=[(s.message_timestamp.iloc[0],la[0],lo[0],cog[0],sog[0],0.0,'ori')]
    for i in range(1,len(t)):
        gap=(t[i]-t[i-1])/60.0
        if gap>1.0:
            tt=np.arange(t[i-1]+60,t[i]-1e-6,60)
            if len(tt):
                sl=CubicHermiteSpline([t[i-1],t[i]],[la[i-1],la[i]],[vla[i-1],vla[i]]); so=CubicHermiteSpline([t[i-1],t[i]],[lo[i-1],lo[i]],[vlo[i-1],vlo[i]])
                for x in tt:
                    f=(x-t[i-1])/(t[i]-t[i-1]); ts=s.message_timestamp.iloc[0]+pd.to_timedelta(x,unit='s')
                    out.append((ts,float(sl(x)),float(so(x)),cog[i-1]+f*((cog[i]-cog[i-1]+180)%360-180),sog[i-1]+f*(sog[i]-sog[i-1]),1.0,'hermite'))
        out.append((s.message_timestamp.iloc[i],la[i],lo[i],cog[i],sog[i],gap,'ori'))
    o=pd.DataFrame(out,columns=['message_timestamp','latitude','longitude','cog','sog','diff','interp']); o['cog']=o.cog%360
    o['mmsi']=m; o['sub_traj']=name; rows.append(o)
r=pd.concat(rows,ignore_index=True)[['mmsi','message_timestamp','latitude','longitude','cog','sog','sub_traj','diff','interp']]
log.append(('final (with interpolated points)',len(r),r.mmsi.nunique()))
r.to_parquet('heldout_all.parquet'); 
for l in log: print(l)
print('subtraj',r.sub_traj.nunique(), r.groupby('sub_traj').size().describe())
print(r.message_timestamp.min(),r.message_timestamp.max())
pd.DataFrame(log,columns=['step','rows','vessels']).to_csv('prep_log.csv',index=False)
