# Diagnosis 6: the 'Wait' habit. Hypothesis: cut answers have a higher and rising share of reasoning lines that open with a doubt marker
for s in ['Wait',' Wait','wait',' wait','Wait,',' Hmm','Actually','However','Ready','Okay','Final','Done']:
    print(repr(s), tok.encode(s).ids, end=' | ')
print()
def line_stats(text):
    lines=[l.strip() for l in text.split('\n') if l.strip()]
    lines=[re.sub(r'^[\*\-\d\.\s]+','',l) for l in lines]
    lines=[l for l in lines if l]
    return lines
def wait_share(lines): 
    return np.mean([bool(re.match(r'\*?(But )?[Ww]ait',l)) for l in lines]) if lines else np.nan
rows=[]
for i,r in enumerate(G1):
    cut = r['cut'] in (True,'True')
    if cut:
        if LS[i][0] is None: continue
        pre=tok.decode(r['_ids'][:LS[i][1]]); unit=tok.decode(r['_ids'][LS[i][1]:LS[i][1]+LS[i][0]])
    else:
        pre=r['text'].split('</think>')[0]; unit=''
    L=line_stats(pre); n=len(L); q=[wait_share(L[int(n*a):int(n*b)]) for a,b in ((0,.25),(.25,.5),(.5,.75),(.75,1))]
    rows.append(dict(src=r['source'],cut=cut,nlines=n,wait_all=wait_share(L),q1=q[0],q2=q[1],q3=q[2],q4=q[3],unit_wait=('Wait' in unit or 'wait' in unit) if cut else np.nan,
                     first_words=collections.Counter(l.split()[0].strip('*,:') for l in L if l.split())))
W=pd.DataFrame(rows)
print(W.groupby(['src','cut'])[['nlines','wait_all','q1','q2','q3','q4','unit_wait']].mean().round(3))
tot=collections.Counter()
for c in W[W.cut].first_words: tot.update(c)
print('top line-opening words in cut answers pre-loop:', tot.most_common(22))
tot2=collections.Counter()
for c in W[~W.cut].first_words: tot2.update(c)
print('top line-opening words in finished answers:', tot2.most_common(22))
