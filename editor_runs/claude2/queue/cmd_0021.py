# Find better newline-indicator neurons and loop-at-newline neurons in block 23; extend probes
isnl=((tk==NL)|(tk==NN))&valid; notnl=valid&~isnl
An=a23[isnl]; Ao=a23[notnl]
gap=np.percentile(An,5,axis=0)-np.percentile(Ao,99.5,axis=0)
gapneg=np.percentile(Ao,0.5,axis=0)-np.percentile(An,95,axis=0)   # neurons LOW at NL
print('NL-high:',[(int(j),round(float(gap[j]),2),np.percentile(An[:,j],[0,5,50]).round(2).tolist(),np.percentile(Ao[:,j],[50,99.5,100]).round(2).tolist()) for j in np.argsort(-gap)[:6]])
print('NL-low:',[(int(j),round(float(gapneg[j]),2)) for j in np.argsort(-gapneg)[:4]])
# loop-late NL vs other NL (exclude early loop reps)
oth_nl=isnl.copy(); oth_nl[mask_loop]=False
for i,ts in early.items(): oth_nl[i,ts]=False
Al=a23[mask_loop]; Aon=a23[oth_nl]
sep=Al.min(0)-Aon.max(0)
sep2=(np.stack([a23[i,loopNL[i][2:]].mean(0) for i in range(3)]).min(0)-np.percentile(Aon,97,axis=0))/(Aon.std(0)+Al.std(0)+1e-3)
print('n other NL',Aon.shape[0])
print('loopNL strict:',[(int(j),round(float(sep[j]),2)) for j in np.argsort(-sep)[:6]])
cand=np.argsort(-sep2)[:8]
for j in cand: print(f" n{j}: loop per-text mean(last3) {[round(float(a23[i,loopNL[i][2:],j].mean()),2) for i in range(3)]} otherNL p50/p97/max {np.percentile(Aon[:,j],[50,97,100]).round(2)} |col| {coln[j]:.2f} offNL max {Ao[:,j].max():.2f}")
