# Check AND neuron in real network: activation at newlines, Final logprob, behaviour after a Final Answer line, false positives
D7=os.path.join(WORK,'fwd_7'); c23=np.load(os.path.join(D7,'mlp_act_23.npy')); tk7=np.load(os.path.join(D7,'tokens.npy')); k7i=np.load(os.path.join(D7,'topk_ids.npy')); k7l=np.load(os.path.join(D7,'topk_logprobs.npy')); h7=np.load(os.path.join(D7,'hidden_24.npy')).astype(np.float64)
v7=tk7>=0
def lp7(i,t):
    lg=h7[i,t]@E64.T; return lg-(np.log(np.exp(lg-lg.max()).sum())+lg.max())
for i in range(3):
    n=int(v7[i].sum()); print('=== text',i,n)
    for t in range(n):
        if tk7[i,t] in (NL,NN) or (i<2 and t>=n-14):
            l=lp7(i,t); top=' '.join(f"{tok.decode([int(k)])!r}:{v:.2f}" for k,v in zip(k7i[i,t,:3],k7l[i,t,:3]))
            nxt=tok.decode([int(tk7[i,t+1])]) if t+1<n else '<end>'
            print(f"{t:3d} {tok.decode([int(tk7[i,t])])!r:9} new={c23[i,t,sstar]:6.2f} n471={c23[i,t,471]:5.2f} | Final={l[FINAL]:6.1f} </think>={l[TH]:6.1f} Wait={l[WAIT]:6.1f} eos={l[EOS]:6.1f} | next={nxt!r} | {top}")
allv=c23[:,:,sstar][v7]; print('new neuron over all tokens: pctl 1/50/99/max',np.percentile(allv,[1,50,99,100]).round(2))
nn_=v7&~((tk7==NL)|(tk7==NN)); print('off-newline max',c23[:,:,sstar][nn_].max().round(2),'text3 max',c23[2,:,sstar][v7[2]].max().round(2))
