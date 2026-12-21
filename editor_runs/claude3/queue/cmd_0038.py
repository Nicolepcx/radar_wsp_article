# Edit W1: remove the Wait injector (L16 N998 col x0), strengthen the Wait brake (L22 N573 col x2). Check purity of the two columns first.
p,n,wn=lens(22,573); print('L22 N573 promotes:',p,'\n suppresses:',n,'colnorm',round(wn,3))
uw=(En[WFAM[:4]]*gf).mean(0)-(En[samp]*gf).mean(0); uw/=np.linalg.norm(uw)
for L,j in ((16,998),(22,573)):
    w=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy()[:,j]; print(f'L{L} N{j}: cos(column, wait-family unembed dir) = {float(w@uw/np.linalg.norm(w)):+.3f}')
c22=ctx(22,573,5)
for a in (0,1): print(f' N573 text{a}: mean {c22[a]["mean"]:+.2f} sd {c22[a]["sd"]:.2f}; LOW: {c22[a]["lo"]}')
def set_cols(spec):
    for n in list(edited()): drop_edit(n)
    byL=collections.defaultdict(list)
    for (L,j,s) in spec: byL[L].append((j,s))
    for L,js in byL.items():
        n=f'model.language_model.layers.{L}.mlp.down_proj.weight'; W=load_original(n).clone()
        for j,s in js: W[:,j]*=s
        save_edit(n,W); print('saved',n,js,'rel change %.4f'%float((W-load_original(n)).norm()/load_original(n).norm()))
set_cols([(16,998,0.0),(22,573,2.0)])
print(edited())
