# Hypothesis: in visible-phase loops detectors 3063/471 fire but </think> can't win; boxed tokens improbable
import numpy as np, torch
D=os.path.join(WORK,'fwd_5'); print(os.listdir(D))
ld=lambda n: np.load(os.path.join(D,n+'.npy'))
tk=ld('tokens'); lp=ld('token_logprobs'); ki=ld('topk_ids'); kl=ld('topk_logprobs'); h24=ld('hidden_24'); h23=ld('hidden_23'); a23=ld('mlp_act_23'); a22=ld('mlp_act_22')
E=load_original('model.language_model.embed_tokens.weight').numpy()
# check logits
lg=h24[0,100]@E.T; l2=lg-np.log(np.exp(lg-lg.max()).sum())-lg.max()
print('check',ki[0,100,:3],kl[0,100,:3],np.argsort(-l2)[:3],np.sort(-l2)[:3]*-1)
def logp(i,t):
    lg=h24[i,t].astype(np.float64)@E.T.astype(np.float64); return lg-(np.log(np.exp(lg-lg.max()).sum())+lg.max()), lg
TH,BS,WAIT,WAIT2,NN,NL,EOS,BOX,FINAL=248069,59,13784,13428,271,198,248046,76367,18770
for i in range(3):
    n=int((tk[i]>=0).sum()); print('=== text',i,n)
    for t in range(n-1):
        if tk[i,t] in (NL,NN) or t>=n-12:
            l,_=logp(i,t)
            top=' '.join(f"{tok.decode([int(k)])!r}:{v:.2f}" for k,v in zip(ki[i,t,:3],kl[i,t,:3]))
            print(f"{t:3d} {tok.decode([int(tk[i,t])])!r:10} n3063={a23[i,t,3063]:5.2f} n471={a23[i,t,471]:5.2f} | lp </think>={l[TH]:6.1f} bs={l[BS]:6.1f} Wait={l[WAIT]:6.1f} nn={l[NN]:6.1f} eos={l[EOS]:6.1f} Final={l[FINAL]:6.1f} | next={tok.decode([int(tk[i,t+1])])!r} | {top}")
