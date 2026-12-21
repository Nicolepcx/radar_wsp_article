# FINAL mechanism check, pooled estimate, saved-edit verification, notes
fo=rd(os.path.join(WORK,'gen_36_original.jsonl')); fe=rd(os.path.join(WORK,'gen_36_edited.jsonl')); feo={r['id']:r for r in fe}
used=set(); [used.update(v) for v in json.load(open(os.path.join(WORK,'round1','splits.json'))).values()]
print('FINAL ids overlap with round-1 splits:',len(used&set(r['id'] for r in fo)),'overlap with DEV:',len(set(my['DEV'])&set(my['FINAL'])))
dF=np.array([float(feo[r['id']]['correct'])-float(r['correct']) for r in fo]); dD=np.array([float(e4[r['id']]['correct'])-float(r['correct']) for r in go])
print('FINAL diff',dF.mean().round(4),'se',(dF.std(ddof=1)/8).round(4)); 
for src in ('gsm8k','math'):
    dd=np.array([float(feo[r['id']]['correct'])-float(r['correct']) for r in fo if r['source']==src]); print(' ',src,dd.mean().round(3),'se',(dd.std(ddof=1)/np.sqrt(len(dd))).round(3))
al=np.concatenate([dF,dD]); print('pooled DEV+FINAL (128) diff',al.mean().round(4),'se',(al.std(ddof=1)/np.sqrt(len(al))).round(4))
print('classes r1',collections.Counter(cls(r) for r in fo)); print('classes ed',collections.Counter(cls(r) for r in fe))
print('transitions',sorted(collections.Counter((cls(r),cls(feo[r['id']])) for r in fo).items(),key=lambda x:-x[1]))
ncl=lambda r: r['text'].count('</think>')
print('answers with >=2 </think>: r1',sum(ncl(r)>=2 for r in fo),'ed',sum(ncl(r)>=2 for r in fe),'| correct with >=2: r1',sum(ncl(r)>=2 and r['correct'] for r in fo),'ed',sum(ncl(r)>=2 and r['correct'] for r in fe),'| run-on tails r1',sum(1 for r in fo if r['cut'] and tailtype(r)=='noNL'),'ed',sum(1 for r in fe if r['cut'] and tailtype(r)=='noNL'))
print('w->r cases n</think> in edited:',sorted(ncl(feo[r['id']]) for r in fo if (not r['correct']) and feo[r['id']]['correct']),'| their round-1 class:',collections.Counter(cls(r) for r in fo if (not r['correct']) and feo[r['id']]['correct']))
print('r->w cases:',[(cls(r),cls(feo[r['id']]),ncl(feo[r['id']])) for r in fo if r['correct'] and not feo[r['id']]['correct']])
print('max </think> count in an edited answer',max(ncl(r) for r in fe),'median tokens of edited cut answers n/a')
print('saved edit:',edited(),'col matches tested:',float((load(P23+'down_proj.weight')[:,SA]-colT).abs().max()),float((load(P23+'down_proj.weight')[:,SB]+colT).abs().max()),'rows changed per tensor',[int(((load(n)-load_original(n)).abs().sum(dim=(1 if 'down' not in n else 0))>0).sum()) for n in edited()],'rel change',[round(float((load(n)-load_original(n)).norm()/load_original(n).norm()),4) for n in edited()])
open(os.path.join(WORK,'notes.md'),'a').write("- pass 35 (GEN both FINAL 32768) failed at engine start, not charged. pass 36 (GEN both, FINAL 64 unused in both rounds, 32768 tok, v4): round-1 39.1 pct (gsm 43.8, math 34.4; cut 42.2), edited 50.0 pct (gsm 59.4, math 40.6; cut 34.4); paired +10.9pp se 5.9; 11 w->r, 4 r->w. FINAL DECISION: keep v4 (slots 1965 and 3109 of layers.23.mlp, column WORK/v4_col.pt).\n")
