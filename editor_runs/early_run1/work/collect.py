import torch, sys
from common import *
split=sys.argv[1]
data=build(split); print(split,'texts',len(data),'D',sum(len(d[1]) for d in data),'C',sum(len(d[2]) for d in data),flush=True)
model=load(); 
HD=[];HC=[];meta=[]
for n,(ids,D,C,r) in enumerate(data):
    x=torch.tensor([ids],device='cuda')
    with torch.no_grad(): o=model(input_ids=x,output_hidden_states=True)
    hs=torch.stack(o.hidden_states)[:,0]      # 25 x T x 1024
    lp=torch.log_softmax(o.logits[0].float(),-1)
    for i in D: HD.append(hs[:,i].cpu()); meta.append(('D',r['id'],r['sample'],i,ids[i],torch.logsumexp(lp[i,WAIT],0).item(),r['cut']))
    for i in C: HC.append(hs[:,i].cpu()); meta.append(('C',r['id'],r['sample'],i,ids[i],torch.logsumexp(lp[i,WAIT],0).item(),r['cut']))
    if n%50==0: print(n,flush=True)
torch.save({'HD':torch.stack(HD),'HC':torch.stack(HC),'meta':meta},f'acts_{split}.pt')
import statistics
print('mean logP(Wait) at D',statistics.mean(m[5] for m in meta if m[0]=='D'),'at C',statistics.mean(m[5] for m in meta if m[0]=='C'))
