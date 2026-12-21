# Check whether pass 1 has finished; if so summarise failure categories of the original model
import os, json, collections
print(sorted(os.listdir(WORK)))
f=f'{WORK}/gen_1.jsonl'
if os.path.exists(f):
    G1=[json.loads(l) for l in open(f)]
    print(len(G1), list(G1[0].keys()))
    r=G1[0]; print({k:(v if not isinstance(v,str) or len(v)<200 else v[:200]+'...') for k,v in r.items()})
