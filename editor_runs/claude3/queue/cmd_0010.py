# Diagnosis 2: what do cut answers look like? Hypothesis: the reasoning reaches the answer early, then loops/drifts without emitting </think>
def show(i, k=450):
    r = G1[i]; t = r['text']; n=len(t)
    print('='*100); print(r['id'], 'tokens', r['tokens'], 'chars', n, 'ref', BYID[r['id']]['answer'])
    print('[START]', t[:k].replace('\n','\\n'))
    for frac in (0.1, 0.5):
        s=int(n*frac); print('[%d%%]'%(frac*100), t[s:s+k].replace('\n','\\n'))
    print('[END]', t[-k:].replace('\n','\\n'))
cut_idx = [i for i,r in enumerate(G1) if r['cut']=='True']
for i in cut_idx[:2] + [j for j in cut_idx if G1[j]['source']=='math'][:2]:
    show(i)
