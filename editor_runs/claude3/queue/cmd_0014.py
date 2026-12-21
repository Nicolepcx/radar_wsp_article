# Prep for TF pass: disk/RAM, prompt lengths, candidate loop texts (prompt + reasoning up to K loop cycles) and their token counts
import shutil, math
print('disk free GB', shutil.disk_usage(WORK).free/1e9)
try:
    mi = open('/proc/meminfo').read().split('\n')[:3]; print(mi)
except Exception as e: print(e)
print(open(os.path.join(WORK,'gen_1_acts','job.json')).read()[:300])
print(repr(G1[0]['prompt'][-160:]))
cands=[]
for i in cut_idx:
    p,s,n = LS[i]
    if p is None or p<12: continue
    r=G1[i]; ids=r['_ids']; npr=len(tok.encode(r['prompt']).ids)
    K = max(4, math.ceil(500/p)); end = s + K*p
    if end>n: continue
    txt = r['prompt'] + tok.decode(ids[:end])
    full = tok.encode(txt).ids
    okk = (full[npr:]==ids[:end]) if len(full)==npr+end else False
    cands.append(dict(i=i, id=r['id'], src=r['source'], p=p, s=s, K=K, npr=npr, ntok=len(full), ok=okk, txt=txt))
C = pd.DataFrame(cands)
print(len(C), 'retokenization exact:', C.ok.mean())
for lim in (2048, 3000, 4000, 6000, 8000):
    sub=C[C.ntok<=lim]; print(lim, len(sub), 'gsm', int((sub.src=='gsm8k').sum()), 'total tokens', int(sub.ntok.sum()))
print(C.sort_values('ntok')[['id','p','s','K','npr','ntok','ok']].head(14).to_string())
