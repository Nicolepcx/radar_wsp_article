# Read TF edited pass (H7 ablation): does in-loop copy confidence drop? collateral on pre-loop text?
def tf_compare(k, label):
    Fd=os.path.join(WORK,'fwd_%d'%k); lp=np.load(os.path.join(Fd,'token_logprobs.npy')); tk=np.load(os.path.join(Fd,'tokens.npy'))
    ti=np.load(os.path.join(Fd,'topk_ids.npy')); tl=np.load(os.path.join(Fd,'topk_logprobs.npy'))
    out={}
    for a,I in enumerate(INFO):
        s0,p,K,n=I['s0'],I['p'],I['K'],I['n']
        assert (tk[a,:n]==np.array(TK[a,:n])).all()
        pre=float(np.nanmean(lp[a,I['npr']:s0-300])); near=float(np.nanmean(lp[a,s0-300:s0]))
        cyc=[float(lp[a,s0+c*p:min(s0+(c+1)*p,n)].mean()) for c in range(K)]
        mn=[float(lp[a,s0+c*p:min(s0+(c+1)*p,n)].min()) for c in range(K)]
        top1=[float((ti[a,s0+c*p-1:min(s0+(c+1)*p,n)-1,0]==tk[a,s0+c*p:min(s0+(c+1)*p,n)]).mean()) for c in range(K)]
        print(label, TXT[a], 'pre %.3f (base %.3f)  near %.3f (base %.3f)'%(pre,BASE[a]['pre'],near,BASE[a]['near']))
        print('   cycle mean logprob:', np.round(cyc,3).tolist()); print('   base              :', np.round(BASE[a]['cyc'],3).tolist())
        print('   cycle min logprob :', np.round(mn,2).tolist()); print('   top1==loop token frac:', np.round(top1,2).tolist())
        out[a]=dict(pre=pre,near=near,cyc=cyc,mn=mn)
    return out, lp, ti, tl
R4, LP4, TI4, TL4 = tf_compare(4,'H7x0')
a=1; I=INFO[a]; s0,p=I['s0'],I['p']
for c in (1,4,7):
    t=s0+c*p+17-1; print('gsm cycle',c,[(tok.decode([int(i)]), round(float(np.exp(l)),3)) for i,l in zip(TI4[a,t,:5],TL4[a,t,:5])])
