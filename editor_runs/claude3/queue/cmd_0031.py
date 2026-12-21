# Localise the 'Wait' push: direct logit attribution of block 21-23 MLP neurons at positions where next token is Wait vs elsewhere
WID=[13784,13428]
gf=g.numpy(); En=E.numpy(); Ebar=(En[:50000].mean(0))   # mean over a vocab subset as baseline direction
H24=ld('hidden_24')
pos=[]; ctl=[]
for a,I in enumerate(INFO):
    n=I['n']; t=np.array(TK[a,:n]); s0=I['s0']+2*I['p']   # exclude deep-loop positions to avoid duplicates
    w=np.where(np.isin(t[1:],WID))[0]; w=w[(w>=I['npr'])&(w<s0)]
    pos+= [(a,int(x)) for x in w]
    c=np.arange(I['npr'],s0); c=c[~np.isin(c,w)]; ctl+=[(a,int(x)) for x in c]
print('Wait positions', len(pos), 'control positions', len(ctl))
lpw=[float(LP[a,t+1]) for a,t in pos]; print('logprob of Wait at those positions: median %.2f, share p>0.5: %.2f'%(np.median(lpw), np.mean(np.exp(lpw)>0.5)))
print('preceding token at Wait positions:', collections.Counter(tok.decode([int(TK[a,t])]) for a,t in pos).most_common(6))
def rmsf(a,t): return float(np.sqrt((np.array(H24[a,t],dtype=np.float32)**2).mean()))
ATTR={}
for L in (21,22,23):
    Wd=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy(); M=ld('mlp_act_%d'%L)
    proj={w:(gf*(En[w]-Ebar))@Wd for w in WID}                     # (3584,) logit push per unit activation (before /rms)
    cw=np.zeros(3584); cc=np.zeros(3584)
    for a,t in pos:
        w=int(TK[a,t+1]); cw+=np.array(M[a,t],dtype=np.float32)*proj[w]/rmsf(a,t)
    cw/=len(pos)
    sub=ctl[::7]
    for a,t in sub: cc+=np.array(M[a,t],dtype=np.float32)*proj[13784]/rmsf(a,t)
    cc/=len(sub)
    ATTR[L]=(cw,cc,proj)
    o=np.argsort(-cw)[:12]
    print(f'block {L}: total MLP push at Wait pos {cw.sum():+.2f} (elsewhere {cc.sum():+.2f}); top neurons:', [(int(j), round(float(cw[j]),2), round(float(cc[j]),2)) for j in o])
    print('     cumulative top 5/10/20/50 push: ', [round(float(np.sort(cw)[::-1][:k].sum()),2) for k in (5,10,20,50)], ' most negative:', [(int(j), round(float(cw[j]),2)) for j in np.argsort(cw)[:4]])
# full logit of Wait relative to baseline from final residual
full=[float((gf*(En[int(TK[a,t+1])]-Ebar))@np.array(H24[a,t],dtype=np.float32)/rmsf(a,t)) for a,t in pos]; print('full (Wait - mean) logit at Wait positions: mean %.2f'%np.mean(full))
