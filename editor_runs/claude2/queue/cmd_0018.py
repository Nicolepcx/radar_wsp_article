# Redo direct-effect calibration with correct gain G=1+g
G=1+g
nhat=np.where(valid[...,None],h24.astype(np.float64)/G,0.0)
part=h23.astype(np.float64)+mlp_out
r=(part*nhat).sum(-1)/np.maximum((nhat*nhat).sum(-1),1e-9)
print('r pctl',np.percentile(r[valid],[5,25,50,75,95]).round(3))
u_true=G*(E64[TH]-E64[262]); print('|G dE_close|',np.linalg.norm(u_true).round(3),'cos(round1 u, true)',(u_close@u_true/np.linalg.norm(u_true)).round(4))
f_fin=G*(E64[FINAL]-Ebar); nF=np.linalg.norm(f_fin); f_fin/=nF; print('|G(E_F-Ebar)|',nF.round(3))
def predict(i,t,delta):
    x=r[i,t]*nhat[i,t]+delta; h=G*x/np.sqrt((x**2).mean()); lg=h@E64.T; return lg-(np.log(np.exp(lg-lg.max()).sum())+lg.max())
l0=predict(0,245,0*f_fin); print('check zero-edit: pred',l0[FINAL].round(2),l0[TH].round(2),l0[WAIT].round(2),'measured',LP[(0,245)][FINAL].round(2) if (0,245) in LP else logp(0,245)[0][FINAL].round(2))
def show(i,t,cF,c3):
    d=(a23[i,t,471]*cF+a23[i,t,3063]*c3)*f_fin
    l0=predict(i,t,0*f_fin); l1=predict(i,t,d); k=np.argsort(-l1)[:2]
    return f"Final {l0[FINAL]:6.1f}->{l1[FINAL]:6.1f} close {l0[TH]:6.1f}->{l1[TH]:6.1f} Wait {l0[WAIT]:5.1f}->{l1[WAIT]:5.1f} top {[tok.decode([int(q)]) for q in k]}"
for (i,t) in [(0,260),(0,290),(1,273),(2,259),(2,281)]:
    for cF in (1.0,1.5,2.0,3.0):
        print(i,t,f"a471={a23[i,t,471]:.2f} a3063={a23[i,t,3063]:.2f} cF={cF}",show(i,t,cF,cF/2))
# side effects: over all positions, predicted p(Final) change for cF=2
worst=[]
for i in range(3):
    n=int(valid[i].sum())
    for t in range(n-1):
        a=a23[i,t,471]*2.0+a23[i,t,3063]*1.0
        if abs(a)<0.3: continue
        l0=predict(i,t,0*f_fin); l1=predict(i,t,a*f_fin)
        worst.append((l1[FINAL],l0[FINAL],i,t,tok.decode([int(tk[i,t])]),tok.decode([int(tk[i,t+1])]),round(float(a23[i,t,471]),2)))
worst.sort(reverse=True)
for w in worst[:25]: print([round(float(w[0]),1),round(float(w[1]),1)]+list(w[2:]))
