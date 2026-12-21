# Paired comparison flip(s=2) vs original on the same 64 problems/seeds; anatomy of remaining cut answers
G7=[json.loads(l) for l in open(f'{WORK}/gen_7.jsonl')]
def paired(GE,GO):
    o=np.array([GO[r['id']]['correct'] for r in GE],float); e=np.array([r['correct'] for r in GE],float); dlt=e-o
    return o.mean(),e.mean(),dlt.mean(),dlt.std(ddof=1)/np.sqrt(len(dlt)),int((dlt>0).sum()),int((dlt<0).sum())
print('all: orig %.3f edit %.3f diff %.3f se %.3f  wrong->right %d right->wrong %d'%paired(G7,G1d))
for s_ in ('gsm8k','math'): print(s_,'orig %.3f edit %.3f diff %.3f se %.3f  w->r %d r->w %d'%paired([r for r in G7 if r['source']==s_],G1d))
# same prefix? how long do edited and original texts agree
def common(a,b):
    n=min(len(a),len(b)); i=0
    while i<n and a[i]==b[i]: i+=1
    return i
cp=[common(r['text'],G1d[r['id']]['text']) for r in G7]; print('common prefix chars edited vs original: median %d, 10/90pct %s'%(np.median(cp),np.percentile(cp,[10,90])))
fin=[r for r in G7 if not r['cut']]; c7=[r for r in G7 if r['cut']]
print('finished: tokens',sorted(r['tokens'] for r in fin))
print('finished: thinking ends with ...',collections.Counter(r['text'][:r['text'].find('</think>')].strip().split('\n')[-1].strip()[:40] for r in fin).most_common(8))
st=[]
for r in c7:
    t=r['text']; p_,off=loop_start(t); L=t.split('\n')
    okl=sum(1 for x in L if x.strip().lstrip('*').strip().startswith(('Okay','OK','Ok')))
    wl=sum(1 for x in L if x.strip().lstrip('*').strip().startswith('Wait'))
    st.append((r['id'],p_,off,len(t),okl,wl,len(L)))
print('cut: n=%d periodic tail: %d; period median %s; Okay-led lines median %.0f (max %d); Wait-led median %.0f; lines median %.0f'%(len(c7),sum(x[1] is not None for x in st),np.median([x[1] for x in st if x[1]]),np.median([x[4] for x in st]),max(x[4] for x in st),np.median([x[5] for x in st]),np.median([x[6] for x in st])))
for x in sorted(st,key=lambda x:-x[4])[:3]+sorted(st,key=lambda x:x[4])[:3]:
    r=[r for r in c7 if r['id']==x[0]][0]; print(x[:6]); print('   TAIL:',json.dumps(r['text'][-330:]))
