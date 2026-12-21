# Hypothesis: cut answers = closed thinking + periodic loop in visible answer
def period(text):
    L=text.split('\n')[:-1]
    L=L[-200:]
    for p in range(1,40):
        if len(L)>3*p and all(L[i]==L[i-p] for i in range(len(L)-2*p,len(L))): return p
    return 0
def cls(r):
    t=r['text']; closed='</think>' in t
    if r['cut']: return 'cut_post' if closed else 'cut_think'
    if r['correct']: return 'ok'
    return 'wrong' if r['extracted'] not in (None,'') else 'noans'
g10=rd(os.path.join(R1,'gen_10.jsonl'))
for nm,g in [('g11',g11),('g10',g10)]:
    print(nm,collections.Counter(cls(r) for r in g), collections.Counter((r['source'],cls(r)) for r in g))
for r in g11:
    c=cls(r)
    if c in('ok',): continue
    t=r['text']; p=period(t)
    i=t.find('</think>')
    print('---',r['id'],c,r['tokens'],'period',p,'think_chars',i,'total',len(t), 'nboxed',t.count('\\boxed'))
    if c.startswith('cut'):
        L=t.split('\n'); print('   TAIL:',repr('\n'.join(L[-(p+1 if p else 4):-1]))[:300])
    if c=='cut_post': print('   AFTER</think>:',repr(t[i:i+250]))
