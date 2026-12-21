# Hypothesis: some block-22/23 neurons fire at loop line starts specifically (not mid-line copy, not ordinary line breaks)
loopNL={0:[230,245,260,275,290],1:[237,246,255,264,273],2:[193,215,237,259,281]}
early={0:[200,215],1:[219,228],2:[129,149,171]}
mask_loop=np.zeros_like(valid); 
for i,ts in loopNL.items(): mask_loop[i,ts]=True
mask_other=valid.copy(); mask_other[mask_loop]=False
for i,ts in early.items(): mask_other[i,ts]=False
# exclude the forced-suffix tails from "other"
mask_other[0,291:]=False; mask_other[1,274:]=False; mask_other[2,282:]=False
nlmask=((tk==NL)|(tk==NN))&mask_other
for nm,A in [('b23',a23),('b22',a22)]:
    lo=A[mask_loop]            # [15,3584]
    per_text=np.stack([A[i,loopNL[i]].mean(0) for i in range(3)])
    oth=A[mask_other]; mx=oth.max(0); p99=np.percentile(oth,99.5,axis=0); nlmx=A[nlmask].max(0)
    score=per_text.min(0)-p99
    idx=np.argsort(-score)[:12]
    print(nm,'n other',oth.shape[0],'n NL other',int(nlmask.sum()))
    for j in idx: print(f"  n{j}: loop mean per text {per_text[:,j].round(2)} last-rep {[round(float(A[i,loopNL[i][-1],j]),2) for i in range(3)]} other p99.5 {p99[j]:.2f} max {mx[j]:.2f} NLmax {nlmx[j]:.2f}")
    for j in ([471,3063] if nm=='b23' else []): print(f"  ref n{j}: loop mean per text {per_text[:,j].round(2)} other p99.5 {p99[j]:.2f} max {mx[j]:.2f} NLmax {nlmx[j]:.2f}")
