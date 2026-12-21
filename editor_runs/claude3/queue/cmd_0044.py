# Read gen_7 (W1 on D1): paired stats vs original, Wait rates, remaining failures (rerun, distinct names)
ORIG1={r['id']:r for r in G1}; RES_W1={r['id']:r for r in G7}
paired(ORIG1,RES_W1,'orig->W1')
wr7=np.array([wait_rate(r)[0] for r in G7]); wr1=np.array([wait_rate(r)[0] for r in G1])
print('share of reasoning lines opening with Wait: orig %.3f -> W1 %.4f ; total wait strings orig %d -> W1 %d'%(np.nanmean(wr1),np.nanmean(wr7),sum(wait_rate(r)[2] for r in G1),sum(wait_rate(r)[2] for r in G7)))
fin7=[r for r in G7 if not iscut(r)]; tk7=np.array([int(r['tokens']) for r in fin7])
print('finished %d: tokens pctiles 10/50/90'%len(fin7), np.percentile(tk7,[10,50,90]), ' correct among finished %.3f'%np.mean([isc(r) for r in fin7]))
cut7=[r for r in G7 if iscut(r)]; per7=[]; ons7=[]; tot7=collections.Counter(); uw7=collections.Counter()
for r in cut7:
    r['_ids']=tok.encode(r['text']).ids; p,s,n=loopstats(r['_ids'])
    if p:
        s=strict_onset(r['_ids'],p); per7.append(p); ons7.append(s); unit=tok.decode(r['_ids'][s:s+p]); r['_loop']=(p,s)
        fw=[l.split()[0].strip('*,:') for l in line_stats(unit) if l.split()]; uw7.update(set(fw))
    tot7.update(l.split()[0].strip('*,:') for l in line_stats(r['text']) if l.split())
print('cut %d (gsm %d, math %d): periodic %d; period pctiles'%(len(cut7),sum(r['source']=='gsm8k' for r in cut7),sum(r['source']=='math' for r in cut7),len(per7)), np.percentile(per7,[10,50,90]) if per7 else None, 'onset pctiles', np.percentile(ons7,[10,50,90]) if ons7 else None)
print('line openers present in loop units (count of loops):', uw7.most_common(14))
print('top line openers in all cut texts:', tot7.most_common(16))
print('had "Final Answer" in text among cut:', np.mean([bool(re.search(r'Final Answer|final answer is',r['text'])) for r in cut7]))
