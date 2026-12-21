"""mk.py name dirlayer alpha lo hi  : W <- W - alpha * d d^T W for the attention output projection and mlp.down_proj of layers lo..hi"""
import torch, sys
sys.path.insert(0,'/workspace/edit/tools'); import editlib as E
def direction(L, f='acts_math_train.pt'):
    a=torch.load(f); d=a['HD'][:,L].float().mean(0)-a['HC'][:,L].float().mean(0); return d/d.norm()
def make(name,d,alpha,lo,hi,sd=None):
    sd=sd or E.original(); ed={}
    for i in range(lo,hi+1):
        p=f'model.language_model.layers.{i}.'
        for k in (p+'linear_attn.out_proj.weight',p+'self_attn.o_proj.weight',p+'mlp.down_proj.weight'):
            if k in sd:
                W=sd[k].float(); ed[k]=W-alpha*torch.outer(d,d@W)
    return E.save(name,ed)
if __name__=='__main__':
    name,L,al,lo,hi=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
    ch=make(name,direction(L),al,lo,hi); print(name,len(ch),'tensors; rel change', {k.split('layers.')[1]:v['relative_change'] for k,v in ch.items()})
