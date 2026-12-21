import torch, collections, random
a=torch.load('acts_math_train.pt'); HD,HC,meta=a['HD'].float(),a['HC'].float(),a['meta']
mD=[m for m in meta if m[0]=='D']; mC=[m for m in meta if m[0]=='C']
print(HD.shape,HC.shape)
pids=sorted(set(m[1] for m in meta)); random.Random(0).shuffle(pids); fold={p:i%2 for i,p in enumerate(pids)}
fD=torch.tensor([fold[m[1]] for m in mD]); fC=torch.tensor([fold[m[1]] for m in mC])
def auc(s1,s0):
    s=torch.cat([s1,s0]); r=s.argsort().argsort().float()+1
    return ((r[:len(s1)].sum()-len(s1)*(len(s1)+1)/2)/(len(s1)*len(s0))).item()
for L in range(0,25,1):
    res=[]
    for f in (0,1):
        d=HD[fD==f,L].mean(0)-HC[fC==f,L].mean(0); dn=d/d.norm()
        res.append(auc(HD[fD!=f,L]@dn,HC[fC!=f,L]@dn))
    d=HD[:,L].mean(0)-HC[:,L].mean(0)
    sep=(HD[:,L]@d/d.norm()).mean()-(HC[:,L]@d/d.norm()).mean(); sd=(HC[:,L]@d/d.norm()).std()
    print(L,'cvAUC %.3f %.3f'%tuple(res),'|d| %.2f'%d.norm(),'resid norm %.1f'%HC[:,L].norm(dim=-1).mean(),'sep/sd %.2f'%(sep/sd))
# cosine between layers' directions
ds=torch.stack([ (HD[:,L].mean(0)-HC[:,L].mean(0)) for L in range(25)]); dn=ds/ds.norm(dim=1,keepdim=True)
print('cos to L16:',[round(x,2) for x in (dn@dn[16]).tolist()])
print('cos to L12:',[round(x,2) for x in (dn@dn[12]).tolist()])
