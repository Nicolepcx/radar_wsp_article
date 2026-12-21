# Evaluate detector designs act = silu(alpha*(g471 + lam*g3063)) * (g66 - mu*u66) on pass-6 and pass-8 functionals
def evald(lam,alpha,mu=1.6,show=True):
    out={}
    for nm,F,V,TK,loops,FPs in [('p6',Fn,valid,tk,{'A-wait-post':(0,[200,215,230,245,260,275,290]),'B-money-post':(1,[219,228,237,246,255,264,273]),'C-wait-think':(2,[129,149,171,193,215,237,259,281])},[]),
                               ('p8',F2,v7,tk8,{'think':(0,[129,149,171,193,215,237,259,281]),'post':(1,[173,188,203,218,233,248,263])},[(2,196)])]:
        S=F[(471,'gate')]+lam*F[(3063,'gate')]; Gn=F[(66,'gate')]-mu*F[(66,'up')]; act=silu(alpha*S)*Gn
        nlm=((TK==NL)|(TK==NN))&V; lm=np.zeros_like(V)
        for k_,(i,ts) in loops.items(): lm[i,ts]=True
        if nm=='p8': lm[0,291]=True; lm[1,[272,287]]=True
        o=act[nlm&~lm]; f=act[V&~nlm]
        if show:
            for k_,(i,ts) in loops.items(): print(f"  {nm} {k_}: {np.round(act[i,ts],1).tolist()}")
            print(f"  {nm} otherNL p50/max {np.percentile(o,[50,100]).round(2)} offNL p1/p99/max {np.percentile(f,[1,99,100]).round(2)}"+(f" FP {act[2,196]:.2f} afterFinalNL {np.round(act[0,291],1)},{np.round(act[1,[272,287]],1).tolist()}" if nm=='p8' else ''))
        out[nm]=act
    return out
for lam,alpha in [(0.3,6),(0.5,6),(0.3,10)]:
    print('lam',lam,'alpha',alpha); _=evald(lam,alpha)
