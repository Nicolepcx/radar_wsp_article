# Rebuild functionals from saved probe passes (8, 14); evaluate swapped detector A = silu(6G)*S minus ceiling B = silu(6(S-0.9u66))*G
import pickle
NL,NN=198,271
zz=np.linspace(0,60,60001); ff=zz*zz/(1+np.exp(-zz))
inv=lambda a: np.interp(np.maximum(a,0),ff,zz)
silu=lambda z: z/(1+np.exp(-z))
def loadF(d,pr):
    A=np.load(os.path.join(WORK,d,'mlp_act_23.npy')).astype(np.float64); T=np.load(os.path.join(WORK,d,'tokens.npy'))
    keys=list(dict.fromkeys(k for (k,s) in pr)); F={}
    for k in keys:
        ap=A[:,:,pr[(k,1)]]; am=A[:,:,pr[(k,-1)]]; F[k]=np.where(ap>=am,inv(ap),-inv(am))
    return F,T,A
p2,srcs2=pickle.load(open(os.path.join(WORK,'probes2.pkl'),'rb')); p3=pickle.load(open(os.path.join(WORK,'probes3.pkl'),'rb'))
F2,T2,_=loadF('fwd_8',p2); F3,T3,_=loadF('fwd_14',p3)
def acts(F,kap=0.9):
    S=F[(471,'gate')]+0.5*F[(3063,'gate')]; Gn=F[(66,'gate')]-1.6*F[(66,'up')]
    A=silu(6*Gn)*S; B=silu(6*(S-kap*F[(66,'up')]))*Gn; old=silu(6*S)*Gn
    return A,B,old
for nm,F,T,loops in [('p8',F2,T2,{'think':(0,[193,215,237,259,281]),'post':(1,[188,203,218,233,248,263]),'ctrl-hdr':(2,[196])}),('p14',F3,T3,{'4line':(0,[131,143,155,170,182,194,209,221,260,299]),'money':(1,[171,225,297]),'2line':(2,[163,188,213,238,263,288])})]:
    A,B,old=acts(F); net=A-B; V=T>=0; nl=((T==NL)|(T==NN))&V; lm=np.zeros_like(V)
    for k,(i,ts) in loops.items():
        lm[i,ts]=True; print(f"  {nm} {k}: A {np.round(A[i,ts],1).tolist()} net {np.round(net[i,ts],1).tolist()}")
    off=V&~nl; onl=nl&~lm
    print(f"  {nm} offNL net p1/p50/p99/min/max {np.percentile(net[off],[1,50,99,0,100]).round(2)} (old min {old[off].min():.1f}) | NL(non-listed) net p1/p50/max {np.percentile(net[onl],[1,50,100]).round(2)}")
