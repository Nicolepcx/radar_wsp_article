# New loop shapes: wired neuron activation, Final logprob and functionals at newlines
D14=os.path.join(WORK,'fwd_14'); f23=np.load(os.path.join(D14,'mlp_act_23.npy')).astype(np.float64); tkM=np.load(os.path.join(D14,'tokens.npy')); kMi=np.load(os.path.join(D14,'topk_ids.npy')); kMl=np.load(os.path.join(D14,'topk_logprobs.npy')); hM=np.load(os.path.join(D14,'hidden_24.npy')).astype(np.float64)
vM=tkM>=0
F3={}
for key in keys:
    ap=f23[:,:,probes3[(key,1)]]; am=f23[:,:,probes3[(key,-1)]]; F3[key]=np.where(ap>=am,inv(ap),-inv(am))
def lpm(i,t):
    lg=hM[i,t]@E64.T; return lg-(np.log(np.exp(lg-lg.max()).sum())+lg.max())
start={0:100,1:118,2:112}
for i in range(3):
    n=int(vM[i].sum()); print('=== text',i,n)
    for t in range(start[i],n):
        if tkM[i,t] in (NL,NN):
            l=lpm(i,t); top=' '.join(f"{tok.decode([int(k)])!r}:{v:.1f}" for k,v in zip(kMi[i,t,:2],kMl[i,t,:2]))
            print(f"{t:3d} {tok.decode([int(tkM[i,t])])!r:6} new={f23[i,t,sstar]:6.2f} Final={l[FINAL]:6.1f} cl={l[TH]:6.1f} | g471={F3[(471,'gate')][i,t]:5.2f} g3063={F3[(3063,'gate')][i,t]:5.2f} u3063={F3[(3063,'up')][i,t]:5.2f} g2374={F3[(2374,'gate')][i,t]:5.2f} g564={F3[(564,'gate')][i,t]:5.2f} g66={F3[(66,'gate')][i,t]:5.2f} u66={F3[(66,'up')][i,t]:5.2f} u2392={F3[(2392,'up')][i,t]:5.2f} e271={F3[('emb',271)][i,t]:5.2f} | {top}")
offM=vM&~((tkM==NL)|(tkM==NN)); print('off-newline max act',f23[:,:,sstar][offM].max().round(2))
