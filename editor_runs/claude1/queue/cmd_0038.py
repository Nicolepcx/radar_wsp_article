# Fast version: direct-effect estimate for adding k2 nats/unit closing direction to neuron 471 (batched torch)
Et=E.float(); Rct=torch.tensor(Rc,dtype=torch.float32)
def est_batch(Hm,acts,k2s):
    out={k:[] for k in k2s}
    Hm=torch.tensor(np.asarray(Hm),dtype=torch.float32); acts=torch.tensor(np.asarray(acts),dtype=torch.float32)
    for s_ in range(0,len(Hm),128):
        Z=Hm[s_:s_+128]@Et.T
        for k in k2s:
            Zk=Z+acts[s_:s_+128,None]*(k/6.0)*Rct[None,:]; out[k].append(torch.softmax(Zk,dim=-1)[:,248069].numpy())
    return {k:np.concatenate(v) for k,v in out.items()}
def pack(S): return np.array([Hh[i,t] for Hh,arr,TK,i,t in S]),np.array([arr[i,t] for Hh,arr,TK,i,t in S])
K2=(0,6,10,14)
for nm,S in sets.items():
    Hm,ac=pack(S); P=est_batch(Hm,ac,K2)
    for k in K2: p=P[k]; print('%-46s k2=%2d n=%d median %.1e p95 %.1e max %.3f n>1%%: %d expected closings %.3f'%(nm[:46],k,len(p),np.median(p),np.percentile(p,95),p.max(),(p>0.01).sum(),p.sum()))
P=est_batch(np.array([h9[0,t] for t in repC[2:]]),np.array([b9[0,t] for t in repC[2:]]),K2)
for k in K2: p=P[k]; print('C loop NL (on top of v2) k2=%2d: rep2 %.4f rep5 %.4f rep10 %.4f rep20 %.4f rep39 %.4f ; expected closings over 38 reps %.2f'%(k,p[0],p[3],p[8],p[18],p[-1],p.sum()))
