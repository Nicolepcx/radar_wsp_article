# TF analysis 2: exit points per cycle (alternatives, P(</think>)), and induction-target attention per head (loop vs pre-loop)
for a,I in enumerate(INFO):
    s0,p,K,n=I['s0'],I['p'],I['K'],I['n']
    lp0=np.array(LP[a,s0+p:s0+2*p]); j=int(np.argmin(lp0))     # weakest position within cycle (offset j)
    print(TXT[a],'weakest offset',j,'context:', repr(tok.decode([int(x) for x in TK[a,s0+p+j-6:s0+p+j]])), '-> loop token', repr(tok.decode([int(TK[a,s0+p+j])])))
    for c in (0,1,2,4,K-2):
        t=s0+c*p+j-1
        alts=[(tok.decode([int(i)]), round(float(np.exp(l)),3)) for i,l in zip(TKI[a,t,:6],TKL[a,t,:6])]
        th=[float(np.exp(l)) for i,l in zip(TKI[a,t],TKL[a,t]) if int(i)==248069]
        print('   cycle',c,alts,'P(</think>)=',th)
# attention: mass on induction targets (t+1-k*p, k>=1) for queries in cycles>=2, vs same offsets for queries in the p*4 tokens before loop
res=[]
for L in (3,7,11,15,19,23):
    A=ld('attn_%d'%L)
    for a,I in enumerate(INFO):
        s0,p,K,n=I['s0'],I['p'],I['K'],I['n']
        q=np.arange(s0+2*p, n); 
        att=np.array(A[a][:, s0-4*p:n, :n])   # (8, Q, n)
        off=s0-4*p
        def mass(qs, shift):
            out=np.zeros(8)
            for t in qs:
                ks=[t+shift-k*p for k in range(1,K+1) if 0<=t+shift-k*p]
                ks=[k for k in ks if k>=s0-p]  # only keys inside loop region (incl. one unit before)
                if ks: out+=att[:, t-off, ks].sum(1)
            return out/len(qs)
        ind=mass(q,1); same=mass(q,0)
        qpre=np.arange(s0-4*p, s0-p); indpre=np.array([att[:, t-off, [t+1-p]].sum(1) for t in qpre]).mean(0)
        for h in range(8): res.append(dict(L=L,h=h,text=a,ind=ind[h],same=same[h],ind_pre=indpre[h]))
AT=pd.DataFrame(res)
piv=AT.pivot_table(index=['L','h'],columns='text',values=['ind','same','ind_pre']).round(3)
piv['ind_mean']=piv['ind'].mean(1)
print(piv.sort_values('ind_mean',ascending=False).head(16).to_string())
