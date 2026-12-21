# TF analysis 1: (a) copy confidence by loop cycle, (b) which full-attention heads attend to the induction target in loops
F3=os.path.join(WORK,'fwd_3'); print(sorted(os.listdir(F3))[:6])
ld=lambda n: np.load(os.path.join(F3,n+'.npy'), mmap_mode='r')
TK=ld('tokens'); LP=ld('token_logprobs'); TKI=ld('topk_ids'); TKL=ld('topk_logprobs')
TXT=['math_train_algebra_620','gsm8k_train_6929']
INFO=[]
for a,cid in enumerate(TXT):
    e=SEL2[cid]; n=len(e['ids']); print(cid,'tokens match:', list(TK[a,:n])==e['ids'], 'n',n)
    INFO.append(dict(n=n, s0=e['npr']+e['s'], p=e['p'], K=e['K'], npr=e['npr']))
for a,I in enumerate(INFO):
    s0,p,K,n=I['s0'],I['p'],I['K'],I['n']
    print(TXT[a], 'pre-loop mean logprob (last 300 tok before loop): %.3f'%np.nanmean(LP[a,s0-300:s0]), ' top1 prob there: %.3f'%np.exp(TKL[a,s0-301:s0-1,0]).mean())
    for c in range(K):
        seg=slice(s0+c*p, min(s0+(c+1)*p,n)); lp=np.array(LP[a,seg])
        t1=np.exp(np.array(TKL[a,s0+c*p-1:min(s0+(c+1)*p,n)-1,0]))
        print('  cycle %d: mean logprob %.3f  min %.2f  mean p %.3f  top1 mean %.3f'%(c, lp.mean(), lp.min(), np.exp(lp).mean(), t1.mean()))
    # </think> rank in topk within loop
    inl=np.array(TKI[a,s0:n]); print('  </think> in top20 within loop at', int((inl==248069).any(1).sum()), 'of', n-s0, 'positions; im_end:', int((inl==248046).any(1).sum()))
