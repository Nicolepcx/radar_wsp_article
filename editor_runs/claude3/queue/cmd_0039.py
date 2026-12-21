# Read TF pass 6 (edit W1): effect on P(Wait) at doubt-line starts, collateral elsewhere, alternatives
R6, LP6, TI6, TL6 = tf_compare(6,'W1')
allw=[]
for a,I in enumerate(INFO):
    n=I['n']; t=np.array(TK[a,:n]); w=np.where(np.isin(t,WFAM))[0]; w=w[w>I['npr']]
    for x in w: allw.append((a,int(x)))
pre_w=[(a,x) for a,x in allw if x<INFO[a]['s0']]
d=[float(LP6[a,x]-LP[a,x]) for a,x in pre_w]; b=[float(LP[a,x]) for a,x in pre_w]; e6=[float(LP6[a,x]) for a,x in pre_w]
print('pre-loop wait-family tokens n=%d: base mean logprob %.2f -> edited %.2f ; mean change %.2f (sd %.2f); base p mean %.3f -> %.3f'%(len(d),np.mean(b),np.mean(e6),np.mean(d),np.std(d),np.exp(b).mean(),np.exp(e6).mean()))
oth=[]
for a,I in enumerate(INFO):
    m=np.ones(I['s0'],bool); m[:I['npr']+1]=False
    for (aa,x) in pre_w:
        if aa==a: m[x]=False
    dd=np.array(LP6[a,:I['s0']])-np.array(LP[a,:I['s0']]); oth.append(dd[m])
oth=np.concatenate(oth); print('other pre-loop tokens n=%d: mean logprob change %+.4f, sd %.3f, share |change|>0.5: %.3f, min %.2f max %.2f'%(len(oth),oth.mean(),oth.std(),(np.abs(oth)>0.5).mean(),oth.min(),oth.max()))
print('alternatives at former Wait positions (edited model top-5):')
for a,x in pre_w[:3]+pre_w[8:14]:
    t=x-1; print('  ', repr(tok.decode([int(v) for v in TK[a,max(0,t-8):t+1]])[-34:]), '| base P(Wait)=%.2f edited=%.3f |'%(np.exp(LP[a,x]),np.exp(LP6[a,x])), [(tok.decode([int(i)]), round(float(np.exp(l)),2)) for i,l in zip(TI6[a,t,:5],TL6[a,t,:5])])
