# saved-model check on thinking-on text: P(Wait) at pre-Wait positions, original vs saved edited models
import torch, json, sys, statistics
from common import *
R=[json.loads(l) for l in open('/workspace/edit/evidence/thinking_on_practice.jsonl')][:48]
items=[]
for r in R:
    ids=(tok(r['prompt'],add_special_tokens=False).input_ids+tok(r['text'],add_special_tokens=False).input_ids)[:2500]
    D=[i-1 for i in range(30,len(ids)) if ids[i] in WAIT][:6]
    if D: items.append((ids[:max(D)+2],D))
print('texts',len(items),'positions',sum(len(d) for _,d in items))
for name in ['original']+sys.argv[1:]:
    m=load(E.ORIGINAL if name=='original' else f'{E.MODELS}/{name}'); ps=[]
    for ids,D in items:
        with torch.no_grad(): lg=m(input_ids=torch.tensor([ids],device='cuda')).logits[0,D].float()
        ps+=torch.logsumexp(torch.log_softmax(lg,-1)[:,WAIT],-1).exp().tolist()
    print(name,'P(Wait) at pre-Wait positions in thinking-on text: %.3f'%statistics.mean(ps),flush=True); del m; torch.cuda.empty_cache()
