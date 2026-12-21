# Paired stats v2 vs original and vs flip-only; anatomy of the 40 still-cut answers (period, loop type, where they diverge)
G8=[json.loads(l) for l in open(f'{WORK}/gen_8.jsonl')]; G7d={r['id']:r for r in G7}
print('v2 vs orig: orig %.3f edit %.3f diff %.3f se %.3f w->r %d r->w %d'%paired(G8,G1d)); print('v2 vs flip: flip %.3f v2 %.3f diff %.3f se %.3f w->r %d r->w %d'%paired(G8,G7d))
for s_ in ('gsm8k','math'): print(s_,'v2 vs orig: %.3f %.3f diff %.3f se %.3f w->r %d r->w %d'%paired([r for r in G8 if r['source']==s_],G1d))
c8=[r for r in G8 if r['cut']]; f8=[r for r in G8 if not r['cut']]
print('finished tokens',sorted(r['tokens'] for r in f8))
print('last thinking line of finished:',collections.Counter(r['text'][:r['text'].find('</think>')].rstrip().split('\n')[-1].strip()[:30] for r in f8).most_common(6))
pers=[];types=collections.Counter()
for r in c8:
    t=r['text']; p_,off=loop_start(t); L=t.split('\n'); per=L[-1-p_:-1] if p_ else []
    first=[x.strip().lstrip('*').strip()[:5] for x in per]
    ty='nonperiodic' if p_ is None else ('Okay' if any(f.startswith(('Okay','OK')) for f in first) else 'Wait' if any(f.startswith('Wait') for f in first) else 'other')
    types[(ty, 'p1' if p_==1 else 'p2-4' if p_ and p_<=4 else 'p5+' if p_ else '-')]+=1; pers.append((r['id'],p_,off,len(t),ty))
print(types.most_common())
print('loop onset chars (periodic): median %d ; fraction of text in loop median %.2f'%(np.median([x[2] for x in pers if x[1]]),np.median([1-x[2]/x[3] for x in pers if x[1]])))
# examples by type: print one period for several
shown=collections.Counter()
for x in pers:
    k=(x[4],x[1]==1)
    if x[1] and shown[k]<2:
        shown[k]+=1; r=[r for r in c8 if r['id']==x[0]][0]; L=r['text'].split('\n'); print(x[:5]); print('    PERIOD:',json.dumps('\n'.join(L[-1-x[1]:-1])[:300]))
