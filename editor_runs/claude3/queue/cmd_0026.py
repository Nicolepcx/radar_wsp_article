# Detector specificity: activation of top repetition neurons, pre-loop (all reasoning tokens) vs in-loop, and by cycle
top=NEU.reindex(NEU.eff.abs().sort_values(ascending=False).index).head(14)
for _,r in top.iterrows():
    L,j=int(r.L),int(r.j); M=ld('mlp_act_%d'%L); line=f'L{L} N{j} eff {r.eff:+.1f}: '
    for a,I in enumerate(INFO):
        s0,p,K,n=I['s0'],I['p'],I['K'],I['n']
        x=np.array(M[a,:n,j],dtype=np.float32); pre=x[I['npr']:s0-3*p]; inl=x[s0+2*p:n]
        sgn=np.sign(r.eff); thr=np.percentile(sgn*pre,99)
        cyc=[x[s0+c*p:s0+(c+1)*p].mean() for c in (0,1,2,4,K-2)]
        line+=f' | t{a}: pre mean {pre.mean():+.3f} sd {pre.std():.3f} p99 {thr:+.3f}; inloop mean {inl.mean():+.3f}; frac>p99 {float((sgn*inl>thr).mean()):.2f}; cyc {np.round(cyc,2).tolist()}'
    print(line)
