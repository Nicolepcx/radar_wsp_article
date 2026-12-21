# Read gen_7 (W1 on D1): paired stats vs original, Wait rates, remaining failures (rerun with safe names)
D1IDS=[r['id'] for r in G1]; D1SRC=np.array([r['source'] for r in G1]); G7=rdw('gen_7.jsonl'); e7={r['id']:r for r in G7}
def isc(r): return r['correct'] in (True,'True')
def iscut(r): return r['cut'] in (True,'True')
def paired(ea, eb, label, idl=D1IDS, srcs=D1SRC):
    ca=np.array([isc(ea[i]) for i in idl]); cb=np.array([isc(eb[i]) for i in idl])
    for s in ('gsm8k','math','all'):
        m=(srcs==s) if s!='all' else np.ones(len(idl),bool); d=cb[m].astype(float)-ca[m].astype(float)
        print(label,s,'A %.3f B %.3f diff %+.3f +- %.3f  wrong->right %d right->wrong %d'%(ca[m].mean(),cb[m].mean(),d.mean(),d.std(ddof=1)/np.sqrt(m.sum()),int(((~ca[m])&cb[m]).sum()),int((ca[m]&~cb[m]).sum())))
paired(o,e7,'orig->W1')
def wait_rate(r):
    th=r['text'].split('</think>')[0]; L=line_stats(th); return wait_share(L), len(L), len(re.findall(r'[Ww]ait',th))
wr7=np.array([wait_rate(r)[0] for r in G7]); wr1=np.array([wait_rate(r)[0] for r in G1])
print('share of reasoning lines opening with Wait: orig %.3f -> W1 %.4f ; total wait strings orig %d -> W1 %d'%(np.nanmean(wr1),np.nanmean(wr7),sum(wait_rate(r)[2] for r in G1),sum(wait_rate(r)[2] for r in G7)))
fin7=[r for r in G7 if not iscut(r)]; tk7=np.array([int(r['tokens']) for r in fin7])
print('finished %d: tokens pctiles 10/50/90'%len(fin7), np.percentile(tk7,[10,50,90]), ' correct among finished %.3f'%np.mean([isc(r) for r in fin7]))
cut7=[r for r in G7 if iscut(r)]; per=[]; ons=[]; tot=collections.Counter(); uw=collections.Counter()
for r in cut7:
    r['_ids']=tok.encode(r['text']).ids; p,s,n=loopstats(r['_ids'])
    if p:
        s=strict_onset(r['_ids'],p); per.append(p); ons.append(s); unit=tok.decode(r['_ids'][s:s+p]); r['_loop']=(p,s)
        fw=[l.split()[0].strip('*,:') for l in line_stats(unit) if l.split()]; uw.update(set(fw))
    tot.update(l.split()[0].strip('*,:') for l in line_stats(r['text']) if l.split())
print('cut %d (gsm %d, math %d): periodic %d; period pctiles'%(len(cut7),sum(r['source']=='gsm8k' for r in cut7),sum(r['source']=='math' for r in cut7),len(per)), np.percentile(per,[10,50,90]) if per else None, 'onset pctiles', np.percentile(ons,[10,50,90]) if ons else None)
print('line openers present in loop units (count of loops):', uw.most_common(14))
print('top line openers in all cut texts:', tot.most_common(16))
print('had "Final Answer" in text among cut:', np.mean([bool(re.search(r'Final Answer|final answer is',r['text'])) for r in cut7]))
