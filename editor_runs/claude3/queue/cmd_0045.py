# gen_7 description: Wait rates, finished-answer lengths, remaining cut answers (loops? openers?)
def wait_rate(r):
    th=r['text'].split('</think>')[0]; L=line_stats(th); return wait_share(L), len(L), len(re.findall(r'[Ww]ait',th))
def describe(G, label):
    wr=np.array([wait_rate(r)[0] for r in G])
    print(label,'share of reasoning lines opening with Wait: %.4f ; total wait strings %d'%(np.nanmean(wr),sum(wait_rate(r)[2] for r in G)))
    fin=[r for r in G if not iscut(r)]; tk=np.array([int(r['tokens']) for r in fin])
    print(label,'finished %d: tokens pctiles 10/50/90'%len(fin), np.percentile(tk,[10,50,90]), ' correct among finished %.3f'%np.mean([isc(r) for r in fin]))
    cut=[r for r in G if iscut(r)]; per=[]; ons=[]; tot=collections.Counter(); uw=collections.Counter()
    for r in cut:
        if '_ids' not in r: r['_ids']=tok.encode(r['text']).ids
        p,s,n=loopstats(r['_ids'])
        if p:
            s=strict_onset(r['_ids'],p); per.append(p); ons.append(s); unit=tok.decode(r['_ids'][s:s+p]); r['_loop']=(p,s)
            uw.update(set(l.split()[0].strip('*,:') for l in line_stats(unit) if l.split()))
        tot.update(l.split()[0].strip('*,:') for l in line_stats(r['text']) if l.split())
    print(label,'cut %d (gsm %d, math %d): periodic %d; period pctiles'%(len(cut),sum(r['source']=='gsm8k' for r in cut),sum(r['source']=='math' for r in cut),len(per)), np.percentile(per,[10,50,90]) if per else None, 'onset pctiles', np.percentile(ons,[10,50,90]) if ons else None)
    print(label,'openers present in loop units (n loops):', uw.most_common(12))
    print(label,'top line openers in cut texts:', tot.most_common(14))
    print(label,'cut answers containing "Final Answer": %.2f'%np.mean([bool(re.search(r'Final Answer|final answer is',r['text'])) for r in cut]))
describe(G1,'ORIG'); describe(G7,'W1')
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 7 = forward pass #5 RESULT (generation edited W1 on D1, paired with gen_1 by fixed seeds)
- acc 59/128 = 46.1% vs 17/128 = 13.3%; paired diff +32.8 +- 4.6 pp (gsm +39.1 +- 6.5, math +26.6 +- 6.4); wrong->right 45, right->wrong 3.
- cut share 51.6% (orig 87%); wrong answers 5.  CURRENT BEST EDIT = W1.
""")
