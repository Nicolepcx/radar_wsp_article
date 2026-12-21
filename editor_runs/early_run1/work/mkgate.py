"""One repurposed SwiGLU neuron in layer 15: gate = silu(gain*(e.x - c*(mu.x)/|mu|^2)), up = (mu.x)/|mu|^2 (about 1), down = -(beta/norm) * d16."""
import torch, sys
sys.path.insert(0,'/workspace/edit/tools'); import editlib as E
from mk import direction
P='model.language_model.layers.15.mlp.'
def gate_edit(beta, sd=None, extra=None):
    g=torch.load('/workspace/edit/work/gate_dir.pt'); d=direction(16, '/workspace/edit/work/acts_math_train.pt'); sd=sd or E.original()
    get=lambda k: (extra[k] if extra and k in extra else sd[k]).float().clone()
    G,U,Dn=get(P+'gate_proj.weight'),get(P+'up_proj.weight'),get(P+'down_proj.weight')
    n=int((g['absact15']*sd[P+'down_proj.weight'].float().norm(dim=0)).argmin())
    r=g['mu']/g['mu'].norm()**2
    G[n]=g['gain']*(g['e']-g['c']*r); U[n]=r; Dn[:,n]=-(beta/g['norm'])*d
    return n,{P+'gate_proj.weight':G,P+'up_proj.weight':U,P+'down_proj.weight':Dn}
if __name__=='__main__':
    name,beta=sys.argv[1],float(sys.argv[2]); n,ed=gate_edit(beta)
    ch=E.save(name,ed); print(name,'neuron',n,ch)
