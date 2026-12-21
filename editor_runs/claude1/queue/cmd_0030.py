# (1) siblings: neurons in blocks 18-23 writing strongly against ' Okay' and their loop vs non-loop activation; (2) composition of real loop periods in gen_1
uok=((En[OK]-En.mean(0))*g_)
for b in (19,20,21,22,23):
    wk=DW[b].T@uok; o=np.argsort(-np.abs(wk))[:5]
    P=np.array([ACT[b][i,t] for i,t in loopP]); Pi=np.array([ACT[b][0,t+1] for i,t in loopP if t+1<nA]); O=np.array([ACT[b][i,t] for i,t in oth5])
    print('blk',b,[('n%d'%j,'w %.2f'%wk[j],'loopNL %.2f'%P[:,j].mean(),'loopIndent %.2f'%Pi[:,j].mean(),'other %.2f±%.2f'%(O[:,j].mean(),O[:,j].std())) for j in o])
# net effect on ' Okay' of each block's MLP at loop indents vs at t=304/718 (non-repeat line starts)
for b in (20,21,22,23):
    wk=DW[b].T@uok; li=[t+1 for i,t in loopP if t+1<nA]
    print('blk',b,'MLP write on Okay dir: loop indents %.2f | non-repeat line starts %.2f'%(np.mean([ACT[b][0,t]@wk for t in li]),np.mean([ACT[b][0,t]@wk for t in (304,718,332)])))
# (2) real loops
cW=cO=0; ex=[]
for r in cut:
    p_,off=ROW[r['id']][1],ROW[r['id']][2]
    if p_ is None: continue
    L=r['text'].split('\n'); per=L[-1-p_:-1]
    w=any(x.strip().lstrip('*').strip().startswith('Wait') for x in per); o_=any('Okay' in x or 'OK' in x for x in per)
    cW+=w; cO+=o_
    if not w and len(ex)<6: ex.append((r['id'],p_,[x.strip()[:60] for x in per[:3]]))
print('real loops: period contains a Wait-led line: %d/113; contains Okay/OK: %d/113'%(cW,cO)); 
for e in ex: print('  non-Wait loop',e)
print('Okay-led lines per answer (median) cut %.0f ok %.0f; share of ok answers whose last 300 chars of thinking contain Okay: %d/13'%(np.median([r['text'].count('Okay') for r in cut]),np.median([r['text'].count('Okay') for r in ok]),sum('Okay' in r['text'][max(0,r['text'].find('</think>')-300):r['text'].find('</think>')] for r in ok)))
