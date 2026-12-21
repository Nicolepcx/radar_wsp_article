# Diagnosis 3: are all cut answers periodic loops? period (tokens) and onset position per answer
def loopstats(ids, maxp=3000):
    T = np.array(ids); n=len(T); best=None
    for p in range(1, maxp+1):
        if (T[n-p:]==T[n-2*p:n-p]).mean()>=0.97:
            best=p; break
    if best is None: return None, None, None
    p=best; m = (T[:-p]==T[p:]).astype(float)
    # onset: earliest s with suffix mean >= .97
    cs = np.cumsum(m[::-1])[::-1]; L = np.arange(len(m),0,-1); ok = (cs/L)>=0.97
    s = int(np.argmax(ok)) if ok.any() else None
    return p, s, n
LS = {}
for i in cut_idx:
    r = G1[i]; ids = tok.encode(r['text']).ids
    r['_ids']=ids
    LS[i] = loopstats(ids)
per = np.array([v[0] if v[0] else -1 for v in LS.values()]); ons = np.array([v[1] if v[0] else -1 for v in LS.values()])
print('cut answers', len(cut_idx), 'periodic at end (>=97% match):', int((per>0).sum()))
print('period pctiles', np.percentile(per[per>0],[0,10,25,50,75,90,100]))
print('onset pctiles', np.percentile(ons[per>0],[0,10,25,50,75,90,100]))
print('onset<2000:', int(((ons<2000)&(per>0)).sum()), ' <4000:', int(((ons<4000)&(per>0)).sum()), ' <8000:', int(((ons<8000)&(per>0)).sum()))
print('len tokens of retokenized text', np.percentile([len(G1[i]['_ids']) for i in cut_idx],[0,50,100]))
# non-periodic ones
for i in cut_idx:
    if LS[i][0] is None: print('nonperiodic', G1[i]['id'], repr(G1[i]['text'][-200:]))
