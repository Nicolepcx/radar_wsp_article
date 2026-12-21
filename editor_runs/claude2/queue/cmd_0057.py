# Paired DEV comparison v4 (gen_34) vs round-1; mechanism check
g4=rd(os.path.join(WORK,'gen_34.jsonl')); e4={r['id']:r for r in g4}
d=np.array([float(e4[r['id']]['correct'])-float(r['correct']) for r in go])
print('paired diff',d.mean().round(4),'se',(d.std(ddof=1)/np.sqrt(len(d))).round(4),'w->r',int((d>0).sum()),'r->w',int((d<0).sum()))
for src in ('gsm8k','math'):
    dd=np.array([float(e4[r['id']]['correct'])-float(r['correct']) for r in go if r['source']==src]); print(' ',src,dd.mean().round(3),'se',(dd.std(ddof=1)/np.sqrt(len(dd))).round(3))
print('v4 classes',collections.Counter(cls(r) for r in g4),'run-on tails',sum(1 for r in g4 if r['cut'] and tailtype(r)=='noNL'))
print('transitions',sorted(collections.Counter((cls(r),cls(e4[r['id']])) for r in go).items(),key=lambda x:-x[1]))
nc=lambda g_: [r['text'].count('</think>') for r in g_]
print('n </think> per answer: round-1 pctl 50/75/90/max',np.percentile(nc(go),[50,75,90,100]),'| v4',np.percentile(nc(g4),[50,75,90,100]),'| answers with >=2: r1',sum(x>=2 for x in nc(go)),'v4',sum(x>=2 for x in nc(g4)))
print('v4 correct answers by n</think>:',collections.Counter(min(r['text'].count('</think>'),5) for r in g4 if r['correct']),'| round-1:',collections.Counter(min(r['text'].count('</think>'),5) for r in go if r['correct']))
print('think length (chars before first </think>) median: r1',np.median([r['text'].find('</think>') for r in go if '</think>' in r['text']]),'v4',np.median([r['text'].find('</think>') for r in g4 if '</think>' in r['text']]))
for r in g4:
    if cls(r)=='noans':
        t=r['text']; print('- noans',r['id'][-20:],'tok',r['tokens'],'ncl',t.count('</think>'),'| END',repr(t[-170:]))
for r in g4:
    o=eo[r['id']]
    if o['correct'] and not r['correct']: print('- r->w',r['id'][-20:],cls(r),'tok',o['tokens'],'->',r['tokens'],'ncl',r['text'].count('</think>'),'extracted',r['extracted'],'ref',prob_ans if False else '')
