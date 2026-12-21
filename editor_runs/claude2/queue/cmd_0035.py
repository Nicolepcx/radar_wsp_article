# Verify wired v2 neuron: activations & logprobs at newlines / indents; control-text side effects
D11=os.path.join(WORK,'fwd_11'); e23=np.load(os.path.join(D11,'mlp_act_23.npy')); tkE=np.load(os.path.join(D11,'tokens.npy')); kEi=np.load(os.path.join(D11,'topk_ids.npy')); kEl=np.load(os.path.join(D11,'topk_logprobs.npy')); hE=np.load(os.path.join(D11,'hidden_24.npy')).astype(np.float64); lpE=np.load(os.path.join(D11,'token_logprobs.npy'))
vE=tkE>=0
def lpx(i,t):
    lg=hE[i,t]@E64.T; return lg-(np.log(np.exp(lg-lg.max()).sum())+lg.max())
for i in range(2):
    n=int(vE[i].sum()); print('=== text',i,n)
    for t in range(60,n):
        prevnl = tkE[i,t-1] in (NL,NN)
        if tkE[i,t] in (NL,NN) or (prevnl and i==1) or (i==1 and t>=2 and tkE[i,t-2] in (NL,NN)):
            l=lpx(i,t); top=' '.join(f"{tok.decode([int(k)])!r}:{v:.2f}" for k,v in zip(kEi[i,t,:3],kEl[i,t,:3]))
            print(f"{t:3d} {tok.decode([int(tkE[i,t])])!r:11} new={e23[i,t,sstar]:6.2f} n471={e23[i,t,471]:5.2f} n3063={e23[i,t,3063]:5.2f} | Final={l[FINAL]:6.1f} </think>={l[TH]:6.1f} | {top}")
allv=e23[:,:,sstar][vE]; offm=vE&~((tkE==NL)|(tkE==NN))
print('new neuron all tokens pctl 1/50/99/max',np.percentile(allv,[1,50,99,100]).round(2),'off-newline max',e23[:,:,sstar][offm].max().round(2))
n=int(vE[2].sum()); print('control text: max act',e23[2,:n,sstar].max().round(2),'max at newline',max(e23[2,t,sstar] for t in range(n) if tkE[2,t] in (NL,NN)).round(2))
lp8=np.load(os.path.join(D8,'token_logprobs.npy')); assert (tkE[2,:n]==tk8[2,:n]).all()
d=lpE[2,1:n]-lp8[2,1:n]; print('control text token logprob change vs probe model: mean',np.nanmean(d).round(4),'max abs',np.nanmax(np.abs(d)).round(3),'sum',np.nansum(d).round(3))
