# Search blocks 18-23 for persistent repetition detectors at line breaks across loop types (C: bulleted single-line, A: plain single-line x2, D: 4-line cycle)
repC=nlC[k0:]; cycD=nlD[c0:]
GR={'C_early':[(9,0,t) for t in repC[2:8]],'C_late':[(9,0,t) for t in repC[12:]],'A_whatif':[(5,0,t) for t in [444,472,500,528,556,584,612,640,668,696]],'A_write':[(5,0,t) for t in [747,757,767,777,787,797,807,817,827,837]],
    'D_early':[(9,1,t) for t in cycD[4:16]],'D_late':[(9,1,t) for t in cycD[32:]]}
def getact(b,src,i,t): return (A9[b] if src==9 else ACT[b] if src==5 else A[b])[i,t]
neg=[(9,0,t) for t in range(5,repC[0])]+[(9,1,t) for t in range(5,cycD[3])]+[(5,0,t) for t in range(5,388)]+[(5,1,t) for t in range(5,nB)]+[(4,0,t) for t in range(5,n0)]+[(4,1,t) for t in range(5,n1)]
negNL=[x for x in neg if int((tk9 if x[0]==9 else tk5 if x[0]==5 else tk)[x[1],x[2]])==198]
print('neg tokens',len(neg),'neg line breaks',len(negNL))
BEST=[]
for b in range(18,24):
    N=np.array([getact(b,*x) for x in neg]); NN=np.array([getact(b,*x) for x in negNL])
    M={k:np.array([getact(b,*x) for x in v]) for k,v in GR.items()}
    hi=np.percentile(N,99.9,axis=0); lo=np.percentile(N,0.1,axis=0); sd=N.std(0)+1e-6
    up=np.min([M[k].min(0) for k in GR],axis=0)-hi; dn=lo-np.max([M[k].max(0) for k in GR],axis=0)
    # softer: use group means, and separation from negative line breaks (max) 
    upm=np.min([M[k].mean(0) for k in GR],axis=0)-NN.max(0); dnm=NN.min(0)-np.max([M[k].mean(0) for k in GR],axis=0)
    sc=np.maximum(upm,dnm)/sd
    for j in np.argsort(-sc)[:5]:
        BEST.append((float(sc[j]),b,int(j)))
        print('blk%d n%-5d sepNL %.2f sd | means %s | negNL mean %.2f min %.2f max %.2f | neg all: p0.1 %.2f p99.9 %.2f | strict sep %s'%(b,j,sc[j],' '.join('%s %.2f'%(k[:7],M[k][:,j].mean()) for k in GR),NN[:,j].mean(),NN[:,j].min(),NN[:,j].max(),lo[j],hi[j],'YES' if max(up[j],dn[j])>0 else 'no'))
