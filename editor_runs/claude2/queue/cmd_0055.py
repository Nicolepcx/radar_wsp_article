# Paired DEV comparison v3 (gen_33) vs round-1 (gen_32_original); mechanism check
g3=rd(os.path.join(WORK,'gen_33.jsonl')); e3={r['id']:r for r in g3}
d=np.array([float(e3[r['id']]['correct'])-float(r['correct']) for r in go])
print('paired diff',d.mean().round(4),'se',(d.std(ddof=1)/np.sqrt(len(d))).round(4),'w->r',int((d>0).sum()),'r->w',int((d<0).sum()))
for src in ('gsm8k','math'):
    dd=np.array([float(e3[r['id']]['correct'])-float(r['correct']) for r in go if r['source']==src]); print(' ',src,dd.mean().round(3),'se',(dd.std(ddof=1)/np.sqrt(len(dd))).round(3))
print('v3 classes',collections.Counter(cls(r) for r in g3),'| run-on tails v3:',sum(1 for r in g3 if r['cut'] and tailtype(r)=='noNL'),'round-1:',sum(1 for r in go if r['cut'] and tailtype(r)=='noNL'))
print('transitions',collections.Counter((cls(r),cls(e3[r['id']])) for r in go))
nf=[nfinal(r['text']) for r in g3]; print('Final-line counts v3: n answers with >=1:',sum(x>0 for x in nf),'>=5:',sum(x>=5 for x in nf),'max',max(nf),'| round-1 >=1:',sum(nfinal(r['text'])>0 for r in go))
ident=sum(1 for r in go if e3[r['id']]['text']==r['text']); print('identical texts',ident)
for r in g3:
    o=eo[r['id']]; t=r['text']
    if r['correct']!=o['correct'] or nfinal(t)>=3:
        i=t.find('</think>'); fl=[m.start() for m in re.finditer(r'(?m)^\s*Final',t)]
        print('-',r['id'][-22:],cls(o),'->',cls(r),'tok',o['tokens'],'->',r['tokens'],'nFinal',len(fl),'(after think:',sum(x>i for x in fl) if i>=0 else 0,') boxed after think',t[i:].count('\\boxed') if i>=0 else 0,'| first Final line:',repr(t[fl[0]:fl[0]+90]) if fl else '')
