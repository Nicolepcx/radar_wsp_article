# Is there partial output of the failed pass 1 in WORK? If so, summarise it.
import os, json, collections
for x in sorted(os.listdir(WORK)):
    p=os.path.join(WORK,x); print(x, os.path.getsize(p) if os.path.isfile(p) else os.listdir(p)[:10])
cands=[x for x in os.listdir(WORK) if x.startswith('gen_') and x.endswith('.jsonl')]
for c in cands:
    R=[json.loads(l) for l in open(os.path.join(WORK,c))]
    print(c, len(R), list(R[0].keys()))
    print({k:(v if not isinstance(v,str) or len(v)<150 else v[:150]+'...') for k,v in R[0].items()})
