# Anatomy of v3 answers that closed thinking but were still cut: thinking length, boxed present?, number of </think>, loop content; compare with finished ones
cc=[r for r in c10 if '</think>' in r['text']]
rowsC=[]
for r in cc:
    t=r['text']; i=t.find('</think>'); ans=t[i+8:]; ref=str(BYID[r['id']]['answer'])
    bx=re.findall(r'\\boxed\{([^{}]*)\}',ans)
    rowsC.append((r['id'],len(tok.encode(t[:i]).ids),t.count('</think>'),len(bx),(bx[-1] if bx else None),ref[:12],r['correct'],r['extracted'], G1d[r['id']]['correct']))
print('closed-but-cut n=%d ; thinking tokens median %d (min %d max %d); #</think> median %d max %d; with a boxed answer in the answer part: %d; of which last boxed == ref: %d'%(len(cc),np.median([x[1] for x in rowsC]),min(x[1] for x in rowsC),max(x[1] for x in rowsC),np.median([x[2] for x in rowsC]),max(x[2] for x in rowsC),sum(x[3]>0 for x in rowsC),sum(1 for x in rowsC if x[4] is not None and x[4].strip()==x[5].strip())))
for x in rowsC[:21]: print('  ',x)
fin_th=[len(tok.encode(r['text'][:r['text'].find('</think>')]).ids) for r in fin]; print('finished: thinking tokens median %d ; correct ones %d, incorrect %d'%(np.median(fin_th),np.median([a for a,r in zip(fin_th,fin) if r['correct']]),np.median([a for a,r in zip(fin_th,fin) if not r['correct']])))
r=cc[0]; t=r['text']; i=t.find('</think>'); print('EXAMPLE',r['id']); print(' before close:',json.dumps(t[i-300:i])); print(' after close:',json.dumps(t[i+8:i+700])); print(' tail:',json.dumps(t[-300:]))
