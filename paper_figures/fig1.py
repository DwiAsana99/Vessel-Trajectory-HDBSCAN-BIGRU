import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams['font.family']='Liberation Sans'
fig=plt.figure(figsize=(18.9,10.5),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,189); ax.set_ylim(0,105); ax.axis('off')
def dash(x0,x1,t):
    ax.add_patch(Rectangle((x0,2),x1-x0,101,fill=False,ls=(0,(4,3)),ec='#666',lw=2.2)); ax.text(x0+3,97.2,t,fontsize=25,fontweight='bold',va='center')
def box(x,y,w,h,t,fs=19):
    ax.add_patch(FancyBboxPatch((x+1,y+1),w-2,h-2,boxstyle='round,pad=1,rounding_size=2',fc='white',ec='black',lw=3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.25)
def arr(pts):
    xs,ys=zip(*pts)
    if len(pts)>2: ax.plot(xs[:-1],ys[:-1],color='black',lw=2.6,solid_capstyle='butt')
    ax.annotate('',xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle='-|>,head_width=0.45,head_length=0.8',color='black',lw=2.6,shrinkA=0,shrinkB=0))
dash(1.5,62,'Pre-processing'); dash(66,130,'Similarity and clustering'); dash(134,187.5,'Prediction and evaluation')
# col1
c1=[('AIS data collection\n(Class A position reports)'),('Data cleaning: duplicates, SOG = 0,\nplaceholder lat/lon, MMSI, COG'),('Single trajectory extraction\n(time gap > 60 min)'),('Trajectory filtering (area, < 100 points,\nvisual screening: 867 sub-trajectories)'),('Interpolation and resampling\n(cubic Hermite, 1 min)')]
ys=[78,60,42,24,6]
for y,t in zip(ys,c1): box(4,y,55,13,t,17.5)
for i in range(4): arr([(31.5,ys[i]),(31.5,ys[i+1]+13)])
# col2
box(70,78,56,13,'Turning-direction features\n(left/right scores from COG)',18.5)
bx=[70,89.5,109]; lab=['HDBSCAN\n(proposed)','DBSCAN\n(baseline)','Random subset\n(reference)']
for x,t in zip(bx,lab): box(x,48,17,14,t,15)
box(70,16,56,16,'Causal assignment of the target to a cluster\n(first 80% of samples; same-MMSI excluded)\nand training pool',15.5)
for x in bx: arr([(98,78),(98,70),(x+8.5,70),(x+8.5,62)]) if x!=89.5 else arr([(98,78),(98,62)])
for x in bx: arr([(x+8.5,48),(x+8.5,32)])
arr([(59,12.5),(64,12.5),(64,84.5),(70,84.5)])
# col3
box(138,78,46,13,'Min-Max normalization (training data)\n(past 5 points \u2192 next displacement)',16.5)
cx=[138,154,170]; lab3=['BiGRU\n(proposed)','LSTM, GRU\n(baselines)','Persistence,\nCV, Kalman\n(baselines)']
for x,t in zip(cx,lab3): box(x,46,14,16,t,14)
box(138,12,46,20,'Evaluation (geodesic, m): MAE, RMSE,\nP90, P95 at 1, 5 and 10 min;\n17 targets and 12 unseen vessels;\npaired Wilcoxon and bootstrap',15)
for x in cx: arr([(161,78),(161,70),(x+7,70),(x+7,62)]) if x!=154 else arr([(161,78),(161,62)])
for x in cx: arr([(x+7,46),(x+7,32)])
arr([(126,24),(132,24),(132,84.5),(138,84.5)])
fig.savefig('figs/fig01_flowchart.png',dpi=200)
