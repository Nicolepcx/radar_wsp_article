# Does induction-head attention on earlier cycles grow with cycle number? (stored attention maps, original model)
for (L,h) in [(15,7),(11,1),(19,5),(23,5),(23,7)]:
    A=ld('attn_%d'%L); line=f'L{L}H{h}: '
    for a,I in enumerate(INFO):
        s0,p,K,n=I['s0'],I['p'],I['K'],I['n']; out=[]; last=[]
        for c in range(1,K):
            qs=np.arange(s0+c*p, min(s0+(c+1)*p,n)); m=0.0; ml=0.0
            for t in qs:
                ks=[t+1-k*p for k in range(1,c+2) if t+1-k*p>=s0-p]
                row=np.array(A[a,h,t,:n]); m+=row[ks].sum(); ml+=row[t+1-p]
            out.append(m/len(qs)); last.append(ml/len(qs))
        line+=f' | text{a} total mass by cycle {np.round(out,2).tolist()} ; on most recent copy only {np.round(last,2).tolist()}'
    print(line)
