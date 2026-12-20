import pandas as pd,numpy as np,json,sys
from scipy.stats import spearmanr
P='/mnt/user-data/uploads/2026-techscience/2026-techscience/pipeline_revisi/'
HELD=sys.argv[1] if len(sys.argv)>1 else P+'held_partial.csv'
def load(files):
    m=pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(); return m[m.predict_mode=='delta']
def gains(m):
    q=lambda meth: m[m.method==meth].groupby(['target','horizon']).rmse_m.mean()
    g=pd.DataFrame({'kal':q('kalman_cv'),'bigru':q('bigru')}).dropna(); g['gain']=(g.bigru/g.kal-1)*100; return g.reset_index()
mm=load(['main.csv','more.csv','more2.csv']); hh=load([HELD])
f=pd.concat([pd.read_csv(P+'feat_main_all.csv'),pd.read_csv(P+'feat_held.csv')]).set_index('target')
g=pd.concat([gains(mm).assign(s='main'),gains(hh).assign(s='held')])
out={'n_main':int(mm.target.nunique()),'n_held':int(hh.target.nunique()),'groups':{},'rho':{}}
lab=['Steady (< 3%)','Intermediate (3–10%)','Frequent (> 10%)','Low and erratic speed']
for h in (1,5):
    x=g[g.horizon==h].set_index('target').join(f); x['t']=pd.cut(x.frac_turning,[-.01,.03,.10,1.0],labels=lab[:3]).astype(str); x.loc[x.sog_cv>0.3,'t']=lab[3]
    rows=[]
    for l in lab:
        y=x[x.t==l]; rows.append([l,len(y),round(float(y.gain.mean()),1),round(float(y.gain.median()),1),int((y.gain<0).sum()),int((y.s=='held').sum())])
    out['groups'][h]=rows
    xc=x[x.sog_cv<=0.3]; r,p=spearmanr(xc.frac_turning,xc.gain); rm,pm=spearmanr(xc[xc.s=='main'].frac_turning,xc[xc.s=='main'].gain)
    rh,ph=spearmanr(xc[xc.s=='held'].frac_turning,xc[xc.s=='held'].gain)
    out['rho'][h]=dict(n=len(xc),nm=int((xc.s=='main').sum()),nh=int((xc.s=='held').sum()),rho=float(r),p=float(p),rho_main=float(rm),p_main=float(pm),rho_held=float(rh),p_held=float(ph))
fm=f.loc[[t for t in f.index if t in set(mm.target)]]; fh=f.loc[[t for t in f.index if t in set(hh.target)]]
out['med']={'main':float(fm.frac_turning.median()),'held':float(fh.frac_turning.median())}
out['med_sogcv']={'main':float(fm.sog_cv.median()),'held':float(fh.sog_cv.median())}
json.dump(out,open('char.json','w'),indent=1); print(json.dumps(out,indent=1))
