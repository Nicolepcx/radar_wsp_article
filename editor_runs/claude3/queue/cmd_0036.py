# Inspect L16 N998 (and a few others): activation by context, tokens its output column promotes/suppresses
def lens(L,j,k=12):
    w=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy()[:,j]; s=(En[:151000]*gf)@w
    o=np.argsort(s); return [tok.decode([int(i)]) for i in o[-k:][::-1]], [tok.decode([int(i)]) for i in o[:k]], float(np.linalg.norm(w))
def ctx(L,j,k=8):
    M=ld('mlp_act_%d'%L); out=[]
    for a,I in enumerate(INFO):
        x=np.array(M[a,:I['s0']+I['p'],j],dtype=np.float32); t=np.array(TK[a,:I['s0']+I['p']])
        hi=np.argsort(-x)[:k]; lo=np.argsort(x)[:k]
        out.append(dict(mean=float(x.mean()),sd=float(x.std()),p1=float(np.percentile(x,1)),p99=float(np.percentile(x,99)),
                 hi=[(repr(tok.decode([int(v) for v in t[max(0,i-3):i+1]])), repr(tok.decode([int(t[i+1])])) if i+1<len(t) else '', round(float(x[i]),2)) for i in hi[:k]],
                 lo=[(repr(tok.decode([int(v) for v in t[max(0,i-3):i+1]])), repr(tok.decode([int(t[i+1])])) if i+1<len(t) else '', round(float(x[i]),2)) for i in lo[:k]]))
    return out
for (L,j) in [(16,998),(18,1261),(20,1111),(22,8)]:
    p,n,wn=lens(L,j); c=ctx(L,j,6)
    print(f'=== L{L} N{j} colnorm {wn:.2f}\n promotes: {p}\n suppresses: {n}')
    for a in (0,1): print(f'  text{a}: mean {c[a]["mean"]:+.2f} sd {c[a]["sd"]:.2f} p1 {c[a]["p1"]:+.2f} p99 {c[a]["p99"]:+.2f}\n    HIGH (context -> next, act): {c[a]["hi"]}\n    LOW: {c[a]["lo"]}')
