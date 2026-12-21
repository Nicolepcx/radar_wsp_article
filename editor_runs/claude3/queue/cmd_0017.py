# Fix: strict loop onset = first token of the first cycle that is followed only by >=90%-matching windows
def strict_onset(ids, p):
    T=np.array(ids); m=(T[:-p]==T[p:]).astype(float); w=max(p,48)
    cs=np.concatenate([[0],np.cumsum(m)]); wm=(cs[w:]-cs[:-w])/w      # wm[i]=mean m[i:i+w]
    bad=np.where(wm<0.9)[0]
    j = int(bad[-1])+1 if len(bad) else 0
    # refine: move forward to first position from which m is all-ones for one full period
    while j < len(m)-p and m[j:j+p].mean()<1.0: j+=1
    return j
rows=[]
for i in cut_idx:
    p,s,n = LS[i]
    if p is None: continue
    s2 = strict_onset(G1[i]['_ids'], p); LS[i]=(p,s2,n)
    r=G1[i]; pre=tok.decode(r['_ids'][:s2]); npr=len(tok.encode(r['prompt']).ids)
    rows.append(dict(i=i,id=r['id'],src=r['source'],p=p,s=s2,npr=npr,final_pre=bool(re.search(r'Final Answer|final answer',pre)),boxed_pre=('\\boxed{' in pre.split('final answer in')[-1]) , n_wait=pre.count('Wait')))
R=pd.DataFrame(rows)
print('strict onset pctiles', np.percentile(R.s,[0,10,25,50,75,90,100]))
print(R.groupby('src').agg(n=('p','size'), onset=('s','median'), final_pre=('final_pre','mean'), wait=('n_wait','median')))
print(R.sort_values('s')[['id','p','s','npr']].head(12).to_string())
open(os.path.join(WORK,'notes.md'),'a').write("\n- CORRECTION: first onset estimate was biased early (<=~1000 tok). Strict onset pctiles (p0,10,25,50,75,90,100): %s\n" % np.percentile(R.s,[0,10,25,50,75,90,100]).tolist())
