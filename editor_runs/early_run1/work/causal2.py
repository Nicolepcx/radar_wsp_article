import torch, sys, statistics, collections
from common import *
a=torch.load('acts_math_train.pt'); HD,HC=a['HD'].float(),a['HC'].float()
dirs={L:(HD[:,L].mean(0)-HC[:,L].mean(0)) for L in range(25)}
data=build('math_val',maxw=2)[::3]
model=load(); layers=model.model.layers
def writers(lo,hi,kinds=('attn','mlp')):
    out=[]
    for i in range(lo,hi+1):
        L=layers[i]; at=L.linear_attn.out_proj if hasattr(L,'linear_attn') else L.self_attn.o_proj
        if 'attn' in kinds: out.append((i,at.weight))
        if 'mlp' in kinds: out.append((i,L.mlp.down_proj.weight))
    return out
orig={id(w):w.detach().clone() for _,w in writers(0,15)}
def restore():
    for _,w in writers(0,15): w.data.copy_(orig[id(w)])
def ablate(d,alpha,lo=0,hi=15,kinds=('attn','mlp')):
    for i,w in writers(lo,hi,kinds):
        dd=d(i) if callable(d) else d
        dd=(dd/dd.norm()).cuda(); w.data.sub_(alpha*torch.outer(dd,dd@w.data))
DOUBT=WAIT+[50821,32645,10883,4213,3850,1921,77264]
def run():
    resD=[]; lps=[]; doubt=[]
    for ids,D,C,r in data:
        with torch.no_grad(): lg=model(input_ids=torch.tensor([ids],device='cuda')).logits[0].float()
        lp=torch.log_softmax(lg[D+C],-1).cpu()
        for k,i in enumerate(D): resD.append(torch.logsumexp(lp[k,WAIT],0).exp().item()); doubt.append(torch.logsumexp(lp[k,DOUBT],0).exp().item())
        lps.append(lp)
    return resD, torch.cat(lps), doubt
isD=[]; 
for ids,D,C,_ in data: isD+=[True]*len(D)+[False]*len(C)
isD=torch.tensor(isD)
base,blp,bd=run()
print('base P(Wait)@D %.3f'%statistics.mean(base),flush=True)
def report(name):
    r,lp,dd=run(); kl=(blp.exp()*(blp-lp)).sum(-1); agree=(lp.argmax(-1)==blp.argmax(-1)).float()
    print('%-34s P(Wait)@D %.3f P(doubt)@D %.3f | KL@C %.4f top1-agree@C %.3f'%(name,statistics.mean(r),statistics.mean(dd),kl[~isD].mean(),agree[~isD].mean()),flush=True)
specs=[('d16 a=1 L12-15',dirs[16],1,12,15,('attn','mlp')),('d16 a=1 L13-15',dirs[16],1,13,15,('attn','mlp')),('d16 a=1 L14-15',dirs[16],1,14,15,('attn','mlp')),
 ('d16 a=1 L15',dirs[16],1,15,15,('attn','mlp')),('d16 a=1 L15 mlp only',dirs[16],1,15,15,('mlp',)),
 ('d16 a=0.5 L10-15',dirs[16],0.5,10,15,('attn','mlp')),('d16 a=0.75 L10-15',dirs[16],0.75,10,15,('attn','mlp')),
 ('d16 a=1 L10-15 attn only',dirs[16],1,10,15,('attn',)),('d16 a=1 L10-15 mlp only',dirs[16],1,10,15,('mlp',)),
 ('d14 a=1 L10-13',dirs[14],1,10,13,('attn','mlp')),('d14 a=1 L0-13',dirs[14],1,0,13,('attn','mlp')),('d15 a=1 L0-14',dirs[15],1,0,14,('attn','mlp')),('d15 a=1 L10-14',dirs[15],1,10,14,('attn','mlp')),
 ('d12 a=1 L0-11',dirs[12],1,0,11,('attn','mlp')),('d12 a=1 L8-11',dirs[12],1,8,11,('attn','mlp')),
 ('perlayer a=1 L0-15',lambda i:dirs[i+1],1,0,15,('attn','mlp')),('perlayer a=1 L10-15',lambda i:dirs[i+1],1,10,15,('attn','mlp')),('perlayer a=1 L6-13',lambda i:dirs[i+1],1,6,13,('attn','mlp'))]
for name,d,al,lo,hi,kinds in specs:
    restore(); ablate(d,al,lo,hi,kinds); report(name)
