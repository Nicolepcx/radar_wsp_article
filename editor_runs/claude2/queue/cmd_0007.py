# Build TF pass-1 texts (round-1 model's own transcripts) and count tokens
byid={}
for nm,g in [('g11',g11),('g10',g10)]:
    for r in g: byid[(nm,r['id'])]=r
def find(nm,suffix):
    c=[r for (n,i),r in byid.items() if n==nm and i.endswith(suffix)]; assert len(c)==1,(suffix,len(c)); return c[0]
def trunc_loop(r,extra=2500):
    t=r['text']; p=period(t); ls=loopstart(t,p)
    end=t.rfind('\n',0,int(ls)+extra)+1   # cut right after a newline = at a loop line start
    return t[:end]
P=[('g11','intermediate_algebra_1048'),('g11','intermediate_algebra_917'),('g11','probability_75'),('g10','gsm8k_train_653'),('g10','intermediate_algebra_780'),('g11','gsm8k_train_3846'),('g11','probability_393'),('g10','gsm8k_train_6359')]
T=[('g11','algebra_258'),('g11','intermediate_algebra_1018'),('g11','number_theory_756'),('g11','intermediate_algebra_848'),('g11','prealgebra_1204'),('g11','intermediate_algebra_742'),('g11','gsm8k_train_327')]
C=[('g11','gsm8k_train_2664'),('g11','gsm8k_train_5098'),('g11','gsm8k_train_3329'),('g11','precalculus_646'),('g11','algebra_516'),('g11','gsm8k_train_6385'),('g11','algebra_558')]
texts=[];meta=[]
for nm,s in P:
    r=find(nm,s); body=trunc_loop(r); suf='\\boxed{'+str(prob[r['id']]['answer'])+'}'
    texts.append(r['prompt']+body+suf); meta.append(dict(grp='P',id=r['id'],nm=nm,body_chars=len(body),suffix=suf,think=r['text'].find('</think>'),ls=loopstart(r['text'],period(r['text'])),p=period(r['text'])))
for nm,s in T:
    r=find(nm,s); body=trunc_loop(r)
    texts.append(r['prompt']+body); meta.append(dict(grp='T',id=r['id'],nm=nm,body_chars=len(body),ls=loopstart(r['text'],period(r['text'])),p=period(r['text'])))
for nm,s in C:
    r=find(nm,s); texts.append(r['prompt']+r['text']+'<|im_end|>'); meta.append(dict(grp='C',id=r['id'],nm=nm,body_chars=len(r['text'])))
ntok=[len(tok.encode(t).ids) for t in texts]
for m,n in zip(meta,ntok): m['ntok']=n; print(m['grp'],m['id'][-25:],n,m.get('p'),m.get('ls'),m.get('think'),m['body_chars'])
print(sum(ntok),max(ntok))
ids0=tok.encode(texts[0]).ids; print(ids0[:8],[tok.decode([i]) for i in ids0[:8]], repr(tok.decode(ids0[-12:])))
