# does an earlier "Wait" in the context raise P(Wait) later? replace earlier Wait tokens by a neutral token and re-measure at later pre-Wait positions
import torch, statistics
from common import *
rep={13784:tok('Now',add_special_tokens=False).input_ids[0],13428:tok(' Now',add_special_tokens=False).input_ids[0],3655:tok(' now',add_special_tokens=False).input_ids[0],11158:tok('now',add_special_tokens=False).input_ids[0]}
print(rep)
R=[r for r in rows('math_train') if r['cut']][::2]
model=load(); res={k:[] for k in range(1,8)}; res2={k:[] for k in range(1,8)}
for r in R:
    ids=(tok(r['prompt'],add_special_tokens=False).input_ids+tok(r['text'],add_special_tokens=False).input_ids)[:3500]
    W=[i for i in range(30,len(ids)) if ids[i] in WAIT][:7]
    if len(W)<2: continue
    ids=ids[:W[-1]+1]; D=[i-1 for i in W]
    ids2=list(ids)
    for i in W: ids2[i]=rep[ids[i]]
    with torch.no_grad():
        a=torch.logsumexp(torch.log_softmax(model(input_ids=torch.tensor([ids],device='cuda')).logits[0,D].float(),-1)[:,WAIT],-1)
        b=torch.logsumexp(torch.log_softmax(model(input_ids=torch.tensor([ids2],device='cuda')).logits[0,D].float(),-1)[:,WAIT],-1)
    for k in range(len(D)): res[k+1].append(a[k].exp().item()); res2[k+1].append(b[k].exp().item())
for k in res:
    if res[k]: print(f'Wait #{k}: n={len(res[k])}  P(Wait) original context {statistics.mean(res[k]):.3f}   earlier Waits replaced by Now {statistics.mean(res2[k]):.3f}')
