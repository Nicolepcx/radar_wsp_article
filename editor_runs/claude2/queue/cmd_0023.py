# Recover functionals from probes; validate; tabulate by position class
D6=os.path.join(WORK,'fwd_6'); b23=np.load(os.path.join(D6,'mlp_act_23.npy')).astype(np.float64); tk6=np.load(os.path.join(D6,'tokens.npy'))
assert (tk6==tk).all()
from scipy.optimize import brentq
zz=np.linspace(0,60,60001); ff=zz*zz/(1+np.exp(-zz))
def inv(a): return np.interp(np.maximum(a,0),ff,zz)
Fn={}
for j in srcs:
    for nm in ('gate','up'):
        ap=b23[:,:,probes[(j,nm,1)]]; am=b23[:,:,probes[(j,nm,-1)]]
        Fn[(j,nm)]=np.where(ap>=am,inv(ap),-inv(am))
silu=lambda z: z/(1+np.exp(-z))
for j in srcs:
    rec=silu(Fn[(j,'gate')])*Fn[(j,'up')]; act=b23[:,:,j]
    print(j,'validation max abs err',np.abs(rec-act)[valid].max().round(3),'corr',np.corrcoef(rec[valid],act[valid])[0,1].round(4))
late={i:loopNL[i][2:] for i in range(3)}
def cls_stats(x):
    lo=[np.round(x[i,loopNL[i]],2).tolist() for i in range(3)]
    return f"offNL p1/50/99 {np.percentile(x[notnl],[1,50,99]).round(2)} | otherNL min/50/max {np.percentile(x[oth_nl],[0,50,100]).round(2)} | loop {lo}"
for key,x in Fn.items(): print(key,cls_stats(x))
