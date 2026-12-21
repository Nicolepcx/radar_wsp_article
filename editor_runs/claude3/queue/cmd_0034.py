# Redo Wait attribution with correct scaling: hidden_24 is post-final-norm. Estimate pre-norm rms rho per position; check index structure of late-block activations
M23=ld('mlp_act_23'); x=np.abs(np.array(M23[0,200:1800],dtype=np.float32)).mean(0)
print('block 23 mean|act| by index block of 512:', [round(float(x[i:i+512].mean()),3) for i in range(0,3584,512)], 'max', float(x.max()), 'argmax', int(x.argmax()))
cn=np.linalg.norm(WD[23],axis=0); print('block 23 down_proj col norm by index block:', [round(float(cn[i:i+512].mean()),3) for i in range(0,3584,512)])
def rho(a,t):
    u=np.array(H24[a,t],dtype=np.float32)/gf; y=np.array(HS[23][a,t],dtype=np.float32)+WD[23]@np.array(M23[a,t],dtype=np.float32)
    r=float(y@u/(u@u)); return r, float(np.linalg.norm(r*u-y)), float(np.linalg.norm(y))
rr=[rho(a,t) for a,t in pos]; print('rho (pre-norm rms) mean %.3f  |attn23 est| %.2f  |h23+mlp23| %.2f'%tuple(np.mean(rr,0)))
vWu=gf*(En[13784]-Ebar)       # multiply pre-norm vector / rho
full=[float((En[int(TK[a,t+1])]-Ebar)@np.array(H24[a,t],dtype=np.float32)) for a,t in pos]; print('full (Wait - mean) logit at Wait pos: %.2f'%np.mean(full), ' at control: %.2f'%np.mean([float((En[13784]-Ebar)@np.array(H24[a,t],dtype=np.float32)) for a,t in ctl2]))
def attr(P, L):
    c=np.zeros(3584)
    for a,t in P:
        c+=np.array(ld('mlp_act_%d'%L)[a,t],dtype=np.float32)*(vWu@WD[L])/rho(a,t)[0]
    return c/len(P)
for L in (23,22,21,20):
    cw=attr(pos,L); cc=attr(ctl2,L); o=np.argsort(-(cw-cc))[:10]
    print(f'block {L}: MLP push Wait-pos {cw.sum():+.2f}, control {cc.sum():+.2f}; top by (Wait-control):', [(int(j), round(float(cw[j]),2), round(float(cc[j]),2)) for j in o])
    print('    cumulative top 5/10/20/50/200 of (Wait-control):', [round(float(np.sort(cw-cc)[::-1][:k].sum()),2) for k in (5,10,20,50,200)], 'bottom 20:', round(float(np.sort(cw-cc)[:20].sum()),2))
# block-level direct contributions with right scale
tot=np.zeros(24); totc=np.zeros(24)
for (P,T) in ((pos,tot),(ctl2,totc)):
    for a,t in P:
        r=rho(a,t)[0]
        for L in range(23): T[L]+=vWu@(np.array(HS[L+1][a,t],dtype=np.float32)-np.array(HS[L][a,t],dtype=np.float32))/r/len(P)
        T[23]+=(vWu@(r*np.array(H24[a,t],dtype=np.float32)/gf-np.array(HS[23][a,t],dtype=np.float32)))/r/len(P)
print('block direct contributions to Wait logit (Wait pos | control):'); print(np.round(tot,2).tolist()); print(np.round(totc,2).tolist())
