# Read gen_5 (H7x0 on D1): paired vs original, are cut answers still loops, what do wrong answers look like
G5=rdw('gen_5.jsonl'); o={r['id']:r for r in G1}; e={r['id']:r for r in G5}
ids=[r['id'] for r in G1]
co=np.array([o[i]['correct'] in (True,'True') for i in ids]); ce=np.array([e[i]['correct'] in (True,'True') for i in ids]); src=np.array([o[i]['source'] for i in ids])
for s in ('gsm8k','math','all'):
    m=(src==s) if s!='all' else np.ones(len(ids),bool); d=ce[m].astype(float)-co[m].astype(float)
    print(s,'orig %.3f edited %.3f diff %.3f +- %.3f  wrong->right %d right->wrong %d'%(co[m].mean(),ce[m].mean(),d.mean(),d.std(ddof=1)/np.sqrt(m.sum()),int(((~co[m])&ce[m]).sum()),int((co[m]&~ce[m]).sum())))
print(collections.Counter((r['source'],r['failure']) for r in G5))
LS5={}; 
for i,r in enumerate(G5):
    if r['cut'] in (True,'True'):
        r['_ids']=tok.encode(r['text']).ids; p,s,n=loopstats(r['_ids'])
        if p: s=strict_onset(r['_ids'],p)
        LS5[i]=(p,s,n)
per5=np.array([v[0] or -1 for v in LS5.values()]); on5=np.array([v[1] if v[0] else -1 for v in LS5.values()])
print('cut',len(LS5),'periodic',int((per5>0).sum()),'period pctiles',np.percentile(per5[per5>0],[10,50,90]),'onset pctiles',np.percentile(on5[per5>0],[10,50,90]))
fin=[r for r in G5 if r['cut'] not in (True,'True')]
print('finished',len(fin),'tokens pctiles',np.percentile([int(r['tokens']) for r in fin],[10,50,90]),'correct',sum(r['correct'] in (True,'True') for r in fin))
for r in [r for r in fin if r['correct'] not in (True,'True')][:6]:
    t=r['text']; print('-'*80); print(r['id'],'tok',r['tokens'],'extracted',r['extracted'],'ref',BYID[r['id']]['answer'],'orig:',o[r['id']]['failure'], o[r['id']]['correct'])
    print('  ...', t[-330:].replace('\n','\\n'))
