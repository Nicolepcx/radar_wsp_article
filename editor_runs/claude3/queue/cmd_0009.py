# Diagnosis 1: failure taxonomy of original model on D1 (which category is largest?)
import pandas as pd
df = pd.DataFrame([{k:v for k,v in r.items() if k not in ('text','prompt')} for r in G1])
df['tokens']=df.tokens.astype(int); df['correct']=df.correct.astype(str)=='True'; df['cut']=df.cut.astype(str)=='True'
df['has_close']=[('</think>' in r['text']) for r in G1]
df['nchar']=[len(r['text']) for r in G1]
print(df.groupby('source').agg(n=('correct','size'), acc=('correct','mean'), cut=('cut','mean'), tok_mean=('tokens','mean'), tok_med=('tokens','median'), close=('has_close','mean')))
print(pd.crosstab(df.source, df.failure))
print(df.tokens.describe())
print(pd.crosstab(df.failure, df.has_close))
print(np.percentile(df.tokens,[10,25,50,75,90]))
print(df[df.failure!='cut_at_max_tokens'].groupby('source').agg(n=('correct','size'), acc=('correct','mean'), tok=('tokens','median')))
