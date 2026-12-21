# Diagnosis 1: failure taxonomy of original model on D1 (which category is largest?)
G1 = rdw('gen_1.jsonl')
r = G1[0]
print(len(G1), {k:(str(v)[:80]) for k,v in r.items()})
import collections
df = pd.DataFrame([{k:v for k,v in r.items() if k not in ('text','prompt')} for r in G1]) if True else None
import pandas as pd
df = pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,str) or len(v)<200} for r in G1])
print(df.columns.tolist())
print(df.head(3).to_string())
