# Capped detector: net = silu(6S)*G - silu(6(S-kap*u471))*G ; evaluate on pass-14 (F3), pass-8 (F2), pass-6 (Fn) functionals
def net_act(F,kap,lam=0.5,alpha=6.0,mu=1.6):
    S=F[(471,'gate')]+lam*F[(3063,'gate')]; Gn=F[(66,'gate')]-mu*F[(66,'up')]
    a1=silu(alpha*S)*Gn; a2=silu(alpha*(S-kap*F[(471,'up')]))*Gn
    return a1,a2
for kap in (0.6,0.8):
    print('kap',kap)
    a1,a2=net_act(F3,kap); net=a1-a2
    for i,(nm,ts) in enumerate([('4-line',[116,131,143,155,170,182,194,209,221,233,248,260,272,287,299]),('money',[171,198,225,252,279,297]),('2-line',[156,163,181,188,206,213,231,238,256,263,281,288])]):
        print(f"  p14 {nm}: a1 {np.round(a1[i,ts],0).tolist()}\n        net {np.round(net[i,ts],1).tolist()}")
    nl=((tkM==NL)|(tkM==NN))&vM; print('  p14 offNL: net max',net[vM&~nl].max().round(2),'min',net[vM&~nl].min().round(1),'| a2 offNL max',a2[vM&~nl].max().round(2))
    a1,a2=net_act(F2,kap); net=a1-a2
    print('  p8 think loop net',np.round(net[0,[193,215,237,259,281]],1).tolist(),'post loop',np.round(net[1,[188,203,218,233,248,263]],1).tolist(),'FP header',net[2,196].round(2),'otherNL max',net[oth8].max().round(2),'offNL max/min',net[off8].max().round(2),net[off8].min().round(1))
    a1,a2=net_act(Fn,kap); net=a1-a2
    print('  p6 A',np.round(net[0,[245,260,275,290]],1).tolist(),'C',np.round(net[2,[237,259,281]],1).tolist(),'otherNL max',net[oth_nl].max().round(2),'offNL max/min',net[notnl].max().round(2),net[notnl].min().round(1))
