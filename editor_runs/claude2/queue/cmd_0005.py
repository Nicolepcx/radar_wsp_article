# Hypothesis: cut answers often contain the reference answer; post-think loops re-emit </think>?; structure of loops
import statistics as st
prob={}
for f in ['gsm8k_train.jsonl','math_train.jsonl']:
    for l in open(os.path.join(PRACTICE,f)):
        d=json.loads(l); prob[d['id']]=d
def loopstart(t,p):
    L=t.split('\n')[:-1]
    if not p: return None
    i=len(L)-1
    while i-p>=0 and L[i]==L[i-p]: i-=1
    return sum(len(x)+1 for x in L[:i+1])  # char pos where periodic region begins
rows=[]
for nm,g in [('g11',g11),('g10',g10)]:
    for r in g:
        c=cls(r)
        if not c.startswith('cut'): continue
        t=r['text']; ans=str(prob[r['id']]['answer']); i=t.find('</think>'); p=period(t); ls=loopstart(t,p)
        th=t if i<0 else t[:i]; vis='' if i<0 else t[i:]
        rows.append(dict(nm=nm,id=r['id'][-22:],c=c,nclose=t.count('</think>'),p=p,ls=ls,think=i,tot=len(t),
            ans=ans[:12],ans_in_think=ans in th,ans_in_vis=ans in vis,boxed_think=th.count('\\boxed'),boxed_vis=vis.count('\\boxed'),
            waits=t.count('Wait'),tailindent=len(t.split('\n')[-2])-len(t.split('\n')[-2].lstrip())))
import pandas as pd
df=pd.DataFrame(rows); pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
print(df.to_string())
print(df.groupby(['nm','c'])[['ans_in_think','ans_in_vis']].mean())
