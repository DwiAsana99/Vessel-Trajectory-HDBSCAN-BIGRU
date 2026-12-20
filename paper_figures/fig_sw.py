import numpy as np,pandas as pd,matplotlib,sys; sys.path.insert(0,'.'); from kal import windows,kstep
matplotlib.use('Agg'); import matplotlib.pyplot as plt
P='/mnt/user-data/uploads/2026-techscience/2026-techscience/pipeline_revisi/'
S=[('636020590-1','hasil_more'),('636022465-1','hasil_more'),('636020578-1','hasil_more')]
W=[('354810000-3','hasil_more'),('525023188-4','hasil_cepat'),('H205027000-5','hasil_ho/t01'),]
fm=pd.concat([pd.read_csv(P+'feat_main_all.csv'),pd.read_csv(P+'feat_held.csv')]).set_index('target')
def load(t,d):
    z=np.load(f'{P}{d}/preds/delta_{t}_hdbscan_bigru_h1.npz',allow_pickle=True)
    lat0=z['true'][:,0].mean(); k=np.array([111.32*np.cos(np.radians(lat0)),110.57])
    f=lambda a:(a[:,::-1])*k
    W,sh=windows(z); Kd=np.array([kstep(w,1) for w in W])
    T,B,C=f(z['true']),f(z['pred']),f(Kd); ok=z['interp']=='ori'
    return T,B,C,ok
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans'})
cT,cC,cB='#555555','#0072B2','#D55E00'
fig,ax=plt.subplots(4,3,figsize=(7.4,9.2),gridspec_kw={'height_ratios':[1.5,0.8,1.5,0.8],'hspace':0.75})
for gi,(grp,lab) in enumerate([(S,'Strong'),(W,'Weak')]):
    for ci,(t,d) in enumerate(grp):
        T,B,C,ok=load(t,d); a=ax[gi*2,ci]; b=ax[gi*2+1,ci]
        eb=np.hypot(*(B-T).T)*1000; ec=np.hypot(*(C-T).T)*1000
        rb=np.sqrt((eb[ok]**2).mean()); rc=np.sqrt((ec[ok]**2).mean()); g=(rb/rc-1)*100
        dd=pd.Series(ec-eb).rolling(40,min_periods=40).mean().values
        j=int(np.nanargmax(dd) if gi==0 else np.nanargmin(dd)); i0=max(0,j-39); sl=slice(i0,j+1)
        Tw,Bw,Cw=T[sl],B[sl],C[sl]
        u=Tw[-1]-Tw[0]; u=u/np.hypot(*u); n=np.array([-u[1],u[0]])
        pr=lambda A:np.c_[(A-Tw[0])@u,(A-Tw[0])@n*1000]
        Tp,Bp,Cp=pr(Tw),pr(Bw),pr(Cw)
        a.plot(Tp[:,0],Tp[:,1],'-',c=cT,lw=1.6,label='Observed',zorder=1)
        a.plot(Cp[:,0],Cp[:,1],'.',c=cC,ms=3,label='Kalman (constant velocity)',zorder=2)
        a.plot(Bp[:,0],Bp[:,1],'.',c=cB,ms=3,label='HDBSCAN + BiGRU',zorder=3)
        a.set_xlabel('Along track (km)'); a.set_ylabel('Cross-track offset (m)')
        a.set_title(f'{t}  (turning minutes {fm.loc[t,"frac_turning"]*100:.0f}%)\nRMSE {rb:.0f} vs Kalman {rc:.0f} m ({g:+.0f}%)',fontsize=7.2)
        x=np.arange(len(T)); sm=lambda e:pd.Series(e).rolling(15,min_periods=1,center=True).mean()
        b.plot(x,sm(ec),c=cC,lw=1.1); b.plot(x,sm(eb),c=cB,lw=1.1); b.axvspan(i0,j,color='#cccccc',alpha=.5,lw=0)
        b.set_xlabel('Minutes into test period'); b.set_ylabel('Error (m)'); b.set_ylim(bottom=0)
        for q in (a,b): q.spines[['top','right']].set_visible(False)
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,markerscale=3,fontsize=8)
fig.subplots_adjust(left=0.1,right=0.98,top=0.925,bottom=0.09,wspace=0.38)
fig.canvas.draw(); r=fig.canvas.get_renderer(); inv=fig.transFigure.inverted()
for gi,tx in enumerate(['A','B']):
    y0=min(ax[gi*2+1,j].get_tightbbox(r).transformed(inv).y0 for j in range(3))
    fig.text(0.54,y0-0.012,'(%s)'%tx,fontsize=9,fontweight='bold',ha='center',va='top')
fig.savefig('figs/fig18_strong_weak.png',dpi=220)
