import torch, sys, statistics, collections
from common import *
from mkgate import gate_edit, P
data=build('math_val',maxw=40,maxlen=4000)[::4]
model=load(); mlp=model.model.layers[15].mlp
orig={k:getattr(mlp,k).weight.detach().clone() for k in ('gate_proj','up_proj','down_proj')}
def setw(ed):
    for k in orig: getattr(mlp,k).weight.data.copy_(ed[P+k+'.weight'].cuda() if ed else orig[k])
def run():
    by=collections.defaultdict(list); lps=[]
    for ids,D,C,r in data:
        with torch.no_grad(): lg=model(input_ids=torch.tensor([ids],device='cuda')).logits[0].float()
        lp=torch.log_softmax(lg[D+C],-1).cpu()
        for k,i in enumerate(D): by[min(k+1,6) if k<3 else (4 if k<5 else 6)].append(torch.logsumexp(lp[k,WAIT],0).exp().item())
        lps.append(lp[len(D):])
    return by, torch.cat(lps)
base,blp=run()
fmt=lambda by: ' '.join(f'#{k}:{statistics.mean(v):.3f}' for k,v in sorted(by.items()))
print('n by index',{k:len(v) for k,v in sorted(base.items())}); print('base           P(Wait) by Wait index (4=#4-5, 6=#6+):',fmt(base),flush=True)
for beta in (1.7,3.4,6.0):
    n,ed=gate_edit(beta); setw(ed); by,lp=run(); kl=(blp.exp()*(blp-lp)).sum(-1)
    print(f'gate beta={beta} (neuron {n}) :',fmt(by),'| KL@C %.4f top1-agree@C %.3f'%(kl.mean(),(lp.argmax(-1)==blp.argmax(-1)).float().mean()),flush=True)
setw(None)
