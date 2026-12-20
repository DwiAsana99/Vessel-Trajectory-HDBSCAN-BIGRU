import numpy as np,glob,os,re,pandas as pd
def xy(a,lat0): return np.c_[(a[:,1])*111320*np.cos(np.radians(lat0)),(a[:,0])*110570]
rows=[]; seen={}
dirs=['hasil_cepat','hasil_extra','hasil_more','hasil_more2']+sorted(glob.glob('hasil_ho/t*'))
for d in dirs:
    for f in glob.glob(d+'/preds/*.npz'):
        b=os.path.basename(f)[:-4]; mt=re.match(r'(delta|abs\w*)_(.+?)_(hdbscan|dbscan|random)_bigru(?:_s\d+)?_h(\d+)$',b)
        if not mt: continue
        pm,t,mode,h=mt.groups(); h=int(h)
        if pm!='delta': continue
        seen.setdefault((t,mode,h),[]).append((d,f))
print(len(seen), len({k[0] for k in seen}))
for (t,mode,h),lst in seen.items():
    d,f=lst[-1]; z=np.load(f,allow_pickle=True)
    pr,tr,cv,it=z['pred'],z['true'],z['cv'],z['interp']
    lat0=tr[:,0].mean(); P=xy(pr,lat0);T=xy(tr,lat0);C=xy(cv,lat0)
    ok=(it=='ori')
    e_b=np.hypot(*(P-T).T); e_c=np.hypot(*(C-T).T)
    n=len(T)
    # course change over the horizon, from true track
    turn=np.full(n,np.nan)
    for j in range(2*h,n):
        d1=T[j-h]-T[j-2*h]; d2=T[j]-T[j-h]
        if np.hypot(*d1)>1 and np.hypot(*d2)>1:
            a=np.degrees(np.arctan2(d1[0]*d2[1]-d1[1]*d2[0],d1@d2)); turn[j]=abs(a)
    for j in range(n):
        if ok[j] and not np.isnan(turn[j]): rows.append((t,mode,h,turn[j],e_b[j],e_c[j]))
df=pd.DataFrame(rows,columns=['target','mode','h','turn','e_bigru','e_cv']); df.to_csv('point_err.csv',index=False); print(len(df))
