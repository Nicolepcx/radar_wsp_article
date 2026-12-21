# Read gen_9 (half strength on D1): Wait rate, paired vs original and vs full strength
G9=rdw('gen_9.jsonl'); RES_H={r['id']:r for r in G9}
paired(ORIG1,RES_H,'orig->W0.5'); paired(RES_W1,RES_H,'W1->W0.5')
describe(G9,'W0.5')
def pre_wait_share(G):
    v=[]
    for r in G:
        th=r['text'].split('</think>')[0]
        if iscut(r):
            if '_ids' not in r: r['_ids']=tok.encode(r['text']).ids
            p,s,n=loopstats(r['_ids'])
            if p: th=tok.decode(r['_ids'][:strict_onset(r['_ids'],p)])
        v.append(wait_share(line_stats(th)))
    return np.nanmean(v)
print('share of pre-loop reasoning lines opening with Wait: orig %.3f | half %.4f | full %.4f'%(pre_wait_share(G1),pre_wait_share(G9),pre_wait_share(G7)))
both=np.array([isc(RES_W1[i]) and isc(RES_H[i]) for i in D1IDS]); either=np.array([isc(RES_W1[i]) or isc(RES_H[i]) for i in D1IDS])
print('correct under both doses %d, under either %d, agreement on correctness %.2f'%(both.sum(),either.sum(),np.mean([isc(RES_W1[i])==isc(RES_H[i]) for i in D1IDS])))
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 9 = forward pass #7 (generation edited W0.5 on D1)
- acc 58/128 = 45.3% (gsm 26/64 = 40.6%, math 32/64 = 50.0%), cut 53%, wrong 3.  vs W1 59/128 (gsm 33, math 26): same overall => accuracy saturates by half strength.
- pooled D1+D2 for W1: orig 10.4% -> 44.3%, diff +33.9 +- 3.7 pp (n=192). By MATH level W1: L1-2 62%, L3 35%, L4 47%, L5 16%.
""")
