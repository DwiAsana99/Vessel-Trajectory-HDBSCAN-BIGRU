import psycopg2,time,pandas as pd,sys
u=open('../.env.txt').read().split('=',1)[1].strip()
c=psycopg2.connect(u,connect_timeout=10); c.set_session(readonly=True); cur=c.cursor()
tr=set(pd.read_parquet('../pipeline_revisi/cache_ais.parquet',columns=['mmsi']).mmsi.unique())
cur.execute("set statement_timeout=30000")
cur.execute("select mmsi from public.ais_vessel_static order by mmsi"); ms=[r[0] for r in cur.fetchall() if r[0] not in tr and 100000000<=r[0]<=799999999]
print('candidates',len(ms),'train',len(tr),flush=True)
Q="""select mmsi,position_time at time zone 'UTC' as message_timestamp,lat as latitude,lon as longitude,cog_deg as cog,sog_knots as sog,msg_type
from public.ais_position where mmsi=%s and msg_type in (1,2,3) and lat between -9.82 and -6.88 and lon between 114.55 and 116.52 order by position_time"""
import os,pickle
st=pickle.load(open('state.pkl','rb')) if os.path.exists('state.pkl') else {'i':0,'out':[]}
t0=time.time()
while st['i']<len(ms) and time.time()-t0<140:
    m=ms[st['i']]
    try:
        cur.execute(Q,(m,)); r=cur.fetchall()
        if r: st['out'].append(pd.DataFrame(r,columns=['mmsi','message_timestamp','latitude','longitude','cog','sog','msg_type']))
    except Exception as e:
        c.rollback(); cur.execute("set statement_timeout=30000"); print('skip',m,str(e)[:40],flush=True)
    st['i']+=1
pickle.dump(st,open('state.pkl','wb'))
print('i',st['i'],'of',len(ms),'vessels with data',len(st['out']),'rows',sum(len(x) for x in st['out']))
if st['i']>=len(ms):
    d=pd.concat(st['out']); d.to_parquet('raw_heldout.parquet'); print('DONE',d.shape,d.mmsi.nunique(),d.message_timestamp.min(),d.message_timestamp.max())
