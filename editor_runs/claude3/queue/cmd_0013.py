# Diagnosis 4: state at loop onset. Hypothesis: many loops start AFTER the model already drafted a final answer (failure to close), else during confusion
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 1 (generation, original, D1=64 gsm8k+64 math, n=1, 32768 tok) -- job failed with CUDA OOM in activation capture (free), but gen_1.jsonl was written
- acc gsm8k 8/64=12.5%, math 9/64=14.1%. 111/128 flagged cut_at_max_tokens (112 by the cut field); none of the cut ones contains </think>.
- all 17 finished answers are correct (median tokens gsm8k 9234, math 4435).
- 109/112 cut answers end in an exact periodic token loop (>=97% match); 3 are 'counting' loops. period median 46 tok (IQR 26-120); onset median 5025 tok (p10 1911, p90 10848).
- => dominant failure = verbatim self-copy loop inside thinking, never emits </think>.
""")
import re
rows=[]
for i in cut_idx:
    p,s,n = LS[i]
    if p is None: continue
    r=G1[i]; ids=r['_ids']; pre = tok.decode(ids[:s]); ref = str(BYID[r['id']]['answer'])
    rows.append(dict(i=i, src=r['source'], p=p, s=s, boxed_pre=('\\boxed' in pre), n_boxed=pre.count('\\boxed'),
                     ref_in_pre=(ref in pre) if len(ref)>=2 else None, n_wait=pre.count('Wait'), n_reread=len(re.findall(r're-?read|re-?evaluat|re-?check',pre)),
                     final_pre=bool(re.search(r'Final Answer|final answer', pre))))
R = pd.DataFrame(rows)
print(R.groupby('src').agg(n=('p','size'), boxed_pre=('boxed_pre','mean'), final_pre=('final_pre','mean'), ref_in_pre=('ref_in_pre','mean'), wait=('n_wait','median'), reread=('n_reread','median'), onset=('s','median')))
# healthy (finished) answers for comparison
H = [r for r in G1 if r['cut'] in (False,'False')]
for r in H: r['_ids']=tok.encode(r['text']).ids
print('finished: n_wait median', np.median([r['text'].count('Wait') for r in H]), 'think-part tokens median', np.median([len(tok.encode(r['text'].split('</think>')[0]).ids) for r in H]))
def unit(i):
    p,s,n = LS[i]; ids=G1[i]['_ids']
    print('-'*90); print(G1[i]['id'], 'period',p,'onset',s, 'ref', BYID[G1[i]['id']]['answer'])
    print('[BEFORE ONSET]', tok.decode(ids[max(0,s-170):s]).replace('\n','\\n'))
    print('[LOOP UNIT]', tok.decode(ids[s:s+min(p,150)]).replace('\n','\\n'))
for i in [R.i[3], R.i[20], R.i[70], R.i[90]]: unit(int(i))
