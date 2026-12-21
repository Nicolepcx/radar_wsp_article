# Rank neurons separating newline tokens from others (pass5 + pass7 acts); build wider probe edit
for n_ in edited(): drop_edit(n_)
Aall=np.concatenate([a23[valid],c23[v7]]).astype(np.float64); isn=np.concatenate([isnl[valid],((tk7==NL)|(tk7==NN))[v7]])
m1=Aall[isn].mean(0); m0=Aall[~isn].mean(0); s1=Aall[isn].std(0); s0=Aall[~isn].std(0)
dp=(m1-m0)/np.sqrt((s1**2+s0**2)/2+1e-6)
top=[int(j) for j in np.argsort(-np.abs(dp)) if int(j)!=sstar][:14]
print('n NL',int(isn.sum()),'n other',int((~isn).sum()))
for j in top: print(f" n{j}: d'={dp[j]:.2f} NL mean {m1[j]:.2f} p5 {np.percentile(Aall[isn][:,j],5):.2f} | other mean {m0[j]:.2f} p99 {np.percentile(Aall[~isn][:,j],99):.2f} | at false-pos (2,196) {c23[2,196,j]:.2f}")
srcs2=[(471,'gate'),(471,'up'),(2374,'gate'),(66,'gate'),(66,'up'),(3063,'gate'),(3063,'up'),(564,'gate')]
for j in top[:12]:
    for nm in ('gate','up'):
        if (j,nm) not in srcs2: srcs2.append((j,nm))
print(len(srcs2),'functionals + 2 embedding dirs')
imp2=np.abs(Aall).max(0)*coln; order2=np.argsort(imp2)
used=set(j for j,_ in srcs2)
spare2=[int(j) for j in order2 if int(j) not in used][:2*(len(srcs2)+2)]
print('max importance of spares',imp2[spare2].max().round(3),'median all',np.median(imp2).round(3))
Wg=Wg0.clone(); Wu=Wu0.clone(); Wd=Wd0.clone(); probes2={}; k=0
def addprobe(key,w):
    global k
    for sgn in (1,-1):
        s=spare2[k]; k+=1; Wg[s]=sgn*w; Wu[s]=sgn*w; Wd[:,s]=0; probes2[(key,sgn)]=s
for (j,nm) in srcs2: addprobe((j,nm),(Wg0 if nm=='gate' else Wu0)[j])
Et=load_original('model.language_model.embed_tokens.weight')
for tid in (NL,NN): addprobe(('emb',tid),Et[tid]/Et[tid].norm()*0.5)
save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
pickle.dump((probes2,srcs2),open(os.path.join(WORK,'probes2.pkl'),'wb')); print(len(probes2),edited())
