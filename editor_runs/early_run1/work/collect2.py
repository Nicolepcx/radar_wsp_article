# normed MLP inputs of layers 13,14,15 + residual after layer 15, at control positions and at pre-Wait positions with their Wait index
import torch, sys
from common import *
split=sys.argv[1]; step=int(sys.argv[2]) if len(sys.argv)>2 else 1
base=build(split,maxw=40,maxlen=4000)[::step]
model=load(); layers=model.model.layers; cap={}
for L in (13,14,15): layers[L].mlp.register_forward_hook(lambda m,inp,out,L=L: cap.__setitem__(L,inp[0].detach()))
act={}
layers[15].mlp.down_proj.register_forward_hook(lambda m,inp,out: act.__setitem__(15,inp[0].detach()))
X={13:[],14:[],15:[]}; H16=[]; meta=[]; asum=torch.zeros(3584,device='cuda'); n=0
for ids,D,C,r in base:
    with torch.no_grad(): o=model.model(input_ids=torch.tensor([ids],device='cuda'),output_hidden_states=True)
    pos=D+C
    for L in X: X[L].append(cap[L][0,pos].cpu())
    H16.append(o.hidden_states[16][0,pos].cpu())
    asum+=act[15][0].abs().sum(0); n+=len(ids)
    for k,i in enumerate(D): meta.append(('D',k+1,i,r['id'],r['sample'],r['cut'],r['correct']))
    for i in C: meta.append(('C',0,i,r['id'],r['sample'],r['cut'],r['correct']))
torch.save({'X':{L:torch.cat(v) for L,v in X.items()},'H16':torch.cat(H16),'meta':meta,'absact15':(asum/n).cpu()},f'acts2_{split}.pt')
print(split,'positions',len(meta),'D',sum(m[0]=='D' for m in meta))
