# how often does the brake neuron fire on ordinary text? normalised activation (1 = typical deep-spiral position) over ALL positions of the original's attempts
import torch, json
from common import *
g=torch.load('gate_dir.pt'); e,mu,c,gain,norm=g['e'].cuda(),g['mu'].cuda(),g['c'],g['gain'],g['norm']
model=load(); cap={}
model.model.layers[15].mlp.register_forward_hook(lambda m,inp,out: cap.__setitem__(0,inp[0].detach()))
for split,step in (('gsm_dev',8),('ife_dev',16),('math_val',10)):
    R=[json.loads(l) for l in open(f'/workspace/edit/results/original__{split}__nothink__4096__s4__n100_full.jsonl')][::step]
    acts=[];early=[];late=[]
    for r in R:
        p=tok(r['prompt'],add_special_tokens=False).input_ids; ids=(p+tok(r['text'],add_special_tokens=False).input_ids)[:4000]
        with torch.no_grad(): model.model(input_ids=torch.tensor([ids],device='cuda'))
        x=cap[0][0,len(p):]; rd=x@mu/mu.norm()**2; a=(torch.nn.functional.silu(gain*(x@e-c*rd))*rd/norm).cpu()
        acts.append(a); early.append(a[:1000]); late.append(a[1000:])
    a=torch.cat(acts); ea=torch.cat(early); la=torch.cat(late)
    print(f'{split}: texts {len(R)} positions {len(a)} | mean act {a.mean():.3f} | share of positions with act>0.3: all {100*(a>0.3).float().mean():.1f}%, first 1000 tokens {100*(ea>0.3).float().mean():.1f}%, after 1000 tokens {100*(la>0.3).float().mean() if len(la) else 0:.1f}% (n={len(la)})')
