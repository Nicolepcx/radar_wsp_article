# which blocks in layers 0-15 write the Wait direction (d16)? projection of each block's output onto unit d16, D minus C
import torch
from common import *
from mk import direction
d=direction(16).cuda()
data=build('math_train')[::3]
model=load(); layers=model.model.layers
outs={}
def hook(name):
    def f(mod,inp,out): outs[name]=(out[0] if isinstance(out,tuple) else out).detach()
    return f
for i,L in enumerate(layers[:16]):
    for nm in ('linear_attn','self_attn','mlp'):
        if hasattr(L,nm): getattr(L,nm).register_forward_hook(hook(f"{i}.{'attn' if nm!='mlp' else 'mlp'}"))
# per-head for full attention layers: capture o_proj input
hin={}
for i in (3,7,11,15):
    layers[i].self_attn.o_proj.register_forward_hook(lambda m,inp,out,i=i: hin.__setitem__(i,inp[0].detach()))
PD=collections.defaultdict(list); PC=collections.defaultdict(list); HDh=collections.defaultdict(list); HCh=collections.defaultdict(list)
for ids,D,C,r in data:
    with torch.no_grad(): o=model.model(input_ids=torch.tensor([ids],device='cuda'),output_hidden_states=True)
    emb=o.hidden_states[0][0]
    for pos,P,Hh in ((D,PD,HDh),(C,PC,HCh)):
        if not pos: continue
        P['emb'].append((emb[pos]@d).cpu())
        for k,v in outs.items(): P[k].append((v[0,pos]@d).cpu())
        for i in (3,7,11,15):
            x=hin[i][0,pos]; W=layers[i].self_attn.o_proj.weight; nh=8; hd=x.shape[-1]//nh
            Hh[i].append(torch.stack([(x[:,h*hd:(h+1)*hd]@W[:,h*hd:(h+1)*hd].T)@d for h in range(nh)],1).cpu())
tot=0
print('block   projD  projC  diff')
for k in ['emb']+[f'{i}.{b}' for i in range(16) for b in ('attn','mlp')]:
    a,b=torch.cat(PD[k]).mean().item(),torch.cat(PC[k]).mean().item(); tot+=a-b
    print(f'{k:8s} {a:6.3f} {b:6.3f} {a-b:6.3f}')
print('total diff',tot)
for i in (3,7,11,15):
    a,b=torch.cat(HDh[i]).mean(0),torch.cat(HCh[i]).mean(0); print('layer',i,'per-head diff',[round(x,3) for x in (a-b).tolist()])
