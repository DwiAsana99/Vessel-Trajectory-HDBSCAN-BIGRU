import numpy as np
def cvp(w,h): return w[:,-1]+(w[:,-1]-w[:,-2])*h
def kstep(z,h,dt=1.0,q=1e-5,r=1e-4):
    F=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]],float);H=np.array([[1,0,0,0],[0,1,0,0]],float)
    Q=np.eye(4)*q;R=np.eye(2)*r;x=np.array([z[0,0],z[0,1],0,0.]);P=np.eye(4)
    for zz in z[1:]:
        x=F@x;P=F@P@F.T+Q;y=zz-H@x;S=H@P@H.T+R;K=P@H.T@np.linalg.inv(S);x=x+K@y;P=(np.eye(4)-K@H)@P
    for _ in range(h): x=F@x
    return x[:2]
def windows(z,h=1,past=5):
    full,cut,true,cv=z['full'],int(z['cut']),z['true'],z['cv']; n=len(true)
    for s in range(-12,13):
        idx=[cut+s+i for i in range(n)]
        if min(idx)<0 or max(idx)+past>len(full): continue
        W=np.stack([full[cut+s+i:cut+s+i+past] for i in range(n)])
        if np.allclose(cvp(W,h),cv,atol=1e-9): return W,s
    return None,None
if __name__=='__main__':
    import glob
    P='/mnt/user-data/uploads/2026-techscience/2026-techscience/pipeline_revisi/'
    for f in glob.glob(P+'hasil_*/**/delta_*_hdbscan_bigru_h1.npz',recursive=True)[:4]:
        z=np.load(f,allow_pickle=True); W,s=windows(z); print(f.split('/')[-1],s,None if W is None else W.shape)
