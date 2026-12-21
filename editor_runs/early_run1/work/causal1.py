import torch, sys, statistics, collections
from common import *
a=torch.load('acts_math_train.pt'); HD,HC=a['HD'].float(),a['HC'].float()
dirs={L:(HD[:,L].mean(0)-HC[:,L].mean(0)) for L in range(25)}
data=build('math_val',maxw=2)[::3]; print('val texts',len(data),'D',sum(len(d[1]) for d in data),'C',sum(len(d[2]) for d in data),flush=True)
model=load(); layers=model.model.layers
def writers(lo,hi):
    out=[]
    for i in range(lo,hi+1):
        L=layers[i]; at=L.linear_attn.out_proj if hasattr(L,'linear_attn') else L.self_attn.o_proj
        out+= [at.weight, L.mlp.down_proj.weight]
    return out
orig={id(w):w.detach().clone() for w in writers(0,15)}
def restore():
    for w in writers(0,15): w.data.copy_(orig[id(w)])
def ablate(d,alpha,lo=0,hi=15):
    d=(d/d.norm()).cuda()
    for w in writers(lo,hi): w.data.sub_(alpha*torch.outer(d,d@w.data))
DOUBT=WAIT+[50821,32645,10883,4213,3850,1921,77264]
def run():
    res={'D':[], 'C':[]}; lps=[]; top=collections.Counter(); doubt=[]
    for ids,D,C,r in data:
        x=torch.tensor([ids],device='cuda')
        with torch.no_grad(): lg=model(input_ids=x).logits[0].float()
        lp=torch.log_softmax(lg[D+C],-1).cpu()
        for k,i in enumerate(D):
            res['D'].append(torch.logsumexp(lp[k,WAIT],0).item()); doubt.append(torch.logsumexp(lp[k,DOUBT],0).exp().item()); top[tok.decode([lp[k].argmax().item()])]+=1
        lps.append(lp)
    return res, torch.cat(lps), top, doubt
nD=sum(len(d[1]) for d in data)
base,blp,btop,bd=run()
print('base: mean logP(Wait)@D %.2f  P(Wait)@D %.3f P(doubt)@D %.3f'%(statistics.mean(base['D']),statistics.mean(torch.tensor(base['D']).exp().tolist()),statistics.mean(bd)), btop.most_common(6),flush=True)
def report(name):
    r,lp,top,dd=run()
    kl=(blp.exp()*(blp-lp)).sum(-1)
    isD=torch.zeros(len(kl),dtype=torch.bool); o=0
    for ids,D,C,_ in data: isD[o:o+len(D)]=True; o+=len(D)+len(C)
    agree=(lp.argmax(-1)==blp.argmax(-1)).float()
    print('%-28s logP(Wait)@D %.2f P(Wait)@D %.3f P(doubt)@D %.3f | KL@C %.4f top1-agree@C %.3f | top@D %s'%(name,statistics.mean(r['D']),statistics.mean(torch.tensor(r['D']).exp().tolist()),statistics.mean(dd),kl[~isD].mean(),agree[~isD].mean(),top.most_common(5)),flush=True)
g=torch.Generator().manual_seed(0)
for L in (12,14,16):
    for al in (0.5,1.0,1.5,2.0):
        restore(); ablate(dirs[L],al); report(f'd{L} a={al} L0-15')
restore(); ablate(dirs[16],1.0,10,15); report('d16 a=1 L10-15')
restore(); ablate(dirs[16],2.0,10,15); report('d16 a=2 L10-15')
for s in range(3):
    rd=torch.randn(1024,generator=g)
    for al in (1.0,2.0):
        restore(); ablate(rd,al); report(f'random{s} a={al} L0-15')
