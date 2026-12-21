# Hypothesis: some neurons in the last blocks are repetition-state detectors: active at loop line breaks, silent on all other tokens
loopP=[(0,t) for t in [747,757,767,777,787,797,807,817,827,837,444,472,500,528,556,584,612,640,668,696]]   # verbatim-repeat line breaks (>=2nd repeat)
lset=set(loopP)
oth5=[(i,t) for i,n in ((0,nA),(1,nB)) for t in range(5,n) if (i,t) not in lset and not (i==0 and t>=388)]   # exclude whole loop region from negatives
nlneg=[(0,t) for t in nlA if t<=360]+[(1,t) for t in nlB]          # line breaks outside loops (incl closings)
print(len(loopP),len(oth5),len(nlneg))
SEL={}
for b in (19,20,21,22,23):
    a5=ACT[b]; P=np.array([a5[i,t] for i,t in loopP]); O=np.array([a5[i,t] for i,t in oth5]); N=np.array([a5[i,t] for i,t in nlneg])
    O4=np.concatenate([A[b][0,5:n0],A[b][1,5:n1]]) if b in A else O
    Oall=np.concatenate([O,O4])
    lo=P.min(0); hi=P.max(0)
    # positive-going detectors: loop min above 99.9th pct of others; negative-going: loop max below 0.1 pct
    up=lo-np.percentile(Oall,99.8,axis=0); dn=np.percentile(Oall,0.2,axis=0)-hi
    sc=np.maximum(up,dn)/ (Oall.std(0)+1e-6)
    o=np.argsort(-sc)[:8]; SEL[b]=o
    print('BLOCK',b,'n neurons fully separated (loop beyond 99.8pct of %d other tokens):'%len(Oall),int((sc>0).sum()))
    for j in o[:8]:
        print('   n%-5d loop mean %.2f [min %.2f max %.2f] | other mean %.2f sd %.2f p0.2 %.2f p99.8 %.2f | non-loop NL mean %.2f max|.| %.2f | w_dg %.3f |col| %.2f'%(j,P[:,j].mean(),lo[j],hi[j],Oall[:,j].mean(),Oall[:,j].std(),np.percentile(Oall[:,j],0.2),np.percentile(Oall[:,j],99.8),N[:,j].mean(),np.abs(N[:,j]).max(),(DW[b].T@dg)[j],np.linalg.norm(DW[b][:,j])))
