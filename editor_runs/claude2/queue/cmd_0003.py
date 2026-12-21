# Hypothesis: round-1 model's cut answers mostly closed </think> and loop in the visible answer
import json,os,re,collections
def rd(p): return [json.loads(l) for l in open(p)]
R1=os.path.join(WORK,'round1')
g11=rd(os.path.join(R1,'gen_11_edited.jsonl'))
print(len(g11), list(g11[0].keys()))
r=g11[0]
for k,v in r.items(): print(k, repr(v)[:300])
splits=json.load(open(os.path.join(R1,'splits.json')))
print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in splits.items()})
