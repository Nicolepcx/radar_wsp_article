# Design AND neuron from measured functionals: act = silu(alpha*S)*Gnl ; check separation on the 862 tokens
g471,g2374,g66,u66,g3063,g564=Fn[(471,'gate')],Fn[(2374,'gate')],Fn[(66,'gate')],Fn[(66,'up')],Fn[(3063,'gate')],Fn[(564,'gate')]
def report(name,S,Gn,alpha):
    act=silu(alpha*S)*Gn
    lo=[np.round(act[i,loopNL[i]],2).tolist() for i in range(3)]
    ea=[np.round(act[i,early[i]],2).tolist() for i in range(3)]
    o=act[oth_nl]; f=act[notnl]
    print(f"{name} a={alpha}: loop {lo} early {ea} | otherNL p50/max {np.percentile(o,[50,100]).round(2)} | offNL p1/p99/max {np.percentile(f,[1,99,100]).round(2)}")
    return act
for lam in (1.2,1.6,2.0):
    Gn=g66-lam*u66
    print('G lam',lam,'loop',[np.round(Gn[i,loopNL[i]],1).tolist() for i in range(3)],'otherNL min/50/max',np.percentile(Gn[oth_nl],[0,50,100]).round(2),'offNL p50/p99/max',np.percentile(Gn[notnl],[50,99,100]).round(2))
Gn=g66-1.6*u66
for name,S in [('S=g471',g471),('S=g471+g2374',g471+g2374),('S=g471+g2374-0.3*up471',g471+g2374-0.3*Fn[(471,'up')])]:
    for alpha in (2,4): act=report(name,S,Gn,alpha)
S=g471+g2374; act=silu(4*S)*Gn
# worst false positives
idx=np.argwhere(valid&~mask_loop)
vals=sorted([(act[i,t],i,t,tok.decode([int(tk[i,t])]),tok.decode([int(tk[i,t+1])]) if t+1<296 and tk[i,t+1]>=0 else '') for i,t in idx],reverse=True)[:12]
for v in vals: print(round(float(v[0]),2),v[1:],'S',round(float(S[v[1],v[2]]),2),'G',round(float(Gn[v[1],v[2]]),2))
