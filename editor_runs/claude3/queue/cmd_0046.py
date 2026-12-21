# What do the remaining W1 loops look like? (pre-onset text and loop unit for 6 cases, 3 gsm + 3 math)
cut7=[r for r in G7 if iscut(r) and '_loop' in r]
def unit7(r, k=260):
    p,s=r['_loop']; i=r['_ids']
    print('-'*90); print(r['id'],'period',p,'onset',s,'ref',BYID[r['id']]['answer'], '| orig:', 'cut' if iscut(ORIG1[r['id']]) else 'finished')
    print('[BEFORE]', tok.decode(i[max(0,s-110):s]).replace('\n','\\n')[-k:]); print('[UNIT]', tok.decode(i[s:s+min(p,90)]).replace('\n','\\n')[:k])
gs=[r for r in cut7 if r['source']=='gsm8k']; ms=[r for r in cut7 if r['source']=='math']
for r in gs[:3]+ms[:3]: unit7(r)
# is the correct answer already present before loop onset?
def ref_before(r):
    p,s=r['_loop']; ref=str(BYID[r['id']]['answer']); pre=tok.decode(r['_ids'][:s]); return (ref in pre) if len(ref)>=2 else None
rb=[ref_before(r) for r in gs]; rb=[x for x in rb if x is not None]; print('gsm loops: reference answer string appears before onset in %.2f (n=%d)'%(np.mean(rb),len(rb)))
