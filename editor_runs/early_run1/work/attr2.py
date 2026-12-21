# gradient attribution: d logP(Wait) / d resid at input of layer L (L=10,12,14,16) at pre-Wait positions; compare with mean-difference directions
import torch
from common import *
a=torch.load('acts_math_train.pt'); HD,HC=a['HD'].float(),a['HC'].float()
data=[x for x in build('math_train') if x[1]][::4]
model=load(); layers=model.model.layers
for p in model.parameters(): p.requires_grad_(False)
Ls=(8,10,12,14,16); G={L:[] for L in Ls}; GX={L:[] for L in Ls}
for ids,D,C,r in data:
    o=model(input_ids=torch.tensor([ids],device='cuda'),output_hidden_states=True)
    hs=o.hidden_states
    for h in hs: h.retain_grad() if h.requires_grad else None
    lp=torch.log_softmax(o.logits[0,D].float(),-1); m=torch.logsumexp(lp[:,WAIT],-1).sum()
    # need grads wrt hidden states: rerun with hooks instead
    break
# hidden states are not leaves w/o requires_grad; use forward pre-hooks to capture and mark
caps={}
def pre(L):
    def f(mod,args,kwargs):
        x=args[0] if args else kwargs['hidden_states']
        x.requires_grad_(True); x.retain_grad(); caps[L]=x
    return f
for L in Ls: layers[L].register_forward_pre_hook(pre(L),with_kwargs=True)
emb=model.get_input_embeddings()
for ids,D,C,r in data:
    e=emb(torch.tensor([ids],device='cuda')).detach().requires_grad_(True)
    o=model(inputs_embeds=e)
    lp=torch.log_softmax(o.logits[0,D].float(),-1); m=torch.logsumexp(lp[:,WAIT],-1).sum(); m.backward()
    for L in Ls:
        g=caps[L].grad[0,D].detach().cpu(); G[L].append(g)
        # grad x (act - control mean): linear estimate of how much moving to the control mean changes logP(Wait)
        GX[L].append((g*(caps[L][0,D].detach().cpu()-HC[:,L].mean(0))).sum(-1))
for L in Ls:
    g=torch.cat(G[L]); gm=g.mean(0); d=HD[:,L].mean(0)-HC[:,L].mean(0)
    cosmean=torch.nn.functional.cosine_similarity(gm,d,dim=0).item()
    coseach=torch.nn.functional.cosine_similarity(g,d[None],dim=1)
    # share of gradient at position that lies along d; and predicted change of logP(Wait) from removing d-component vs random
    dn=d/d.norm(); along=(g@dn)
    print(f'L{L}: n={len(g)} cos(mean grad, d)={cosmean:.3f}  per-position cos mean={coseach.mean():.3f} (random expectation +-{1/32:.3f}); grad along d: {along.mean():.2f} logit/unit; |d|={d.norm():.2f}; grad x (act-ctrl mean) total={torch.cat(GX[L]).mean():.2f}; along-d part={(along*((HD[:,L]@dn).mean()-(HC[:,L]@dn).mean())).mean():.2f}')
