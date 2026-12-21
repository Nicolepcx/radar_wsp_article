# What the new column writes: top raised/lowered tokens per unit activation (direct path through final norm gain), and edit size
col=load(P23+'down_proj.weight')[:,sstar].numpy().astype(np.float64)
dl=(E64*G)@col/0.28   # logit change per unit activation at typical pre-norm rms 0.28
dl=dl-dl.mean()
top=np.argsort(-dl)[:12]; bot=np.argsort(dl)[:6]
print('raised:',[(tok.decode([int(j)]),round(float(dl[j]),2)) for j in top])
print('lowered:',[(tok.decode([int(j)]),round(float(dl[j]),2)) for j in bot])
print('z of Final vs vocab',((dl[FINAL]-dl.mean())/dl.std()).round(1),'per-unit nats on Final',dl[FINAL].round(3),'on </think>',dl[TH].round(3),'on Wait',dl[WAIT].round(3))
for n_ in edited():
    d=(load(n_)-load_original(n_)); print(n_.split('.')[-2], 'rel Frobenius change',float(d.norm()/load_original(n_).norm()))
print('gate row norm new/orig-median',float(load(P23+'gate_proj.weight')[sstar].norm()),float(Wg0.norm(dim=1).median()),'up row',float(load(P23+'up_proj.weight')[sstar].norm()),float(Wu0.norm(dim=1).median()),'col',float(np.linalg.norm(col)),float(Wd0.norm(dim=0).median()))
