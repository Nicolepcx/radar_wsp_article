# Build compact synthetic-loop texts from real transcripts; report sizes
def cutnl(s,n,from_end=False):
    if from_end:
        s2=s[-n:]; j=s2.find('\n'); return s2[j+1:] if j>=0 else s2
    s2=s[:n]; j=s2.rfind('\n'); return s2[:j+1] if j>=0 else s2
def unit(r):
    t=r['text']; p=period(t); L=t.split('\n')[:-1]; return '\n'.join(L[-p:])+'\n', p
def mk(nm,s,phase,suffix_kind,reps=10,h=300):
    r=find(nm,s); t=r['text']; ans=str(prob[r['id']]['answer']); i=t.find('</think>'); u,p=unit(r)
    if phase=='P':
        th=t[:i]; vis=t[i+len('</think>'):]
        body=cutnl(th,h)+cutnl(th,h,True).rstrip('\n')+'\n</think>'+cutnl(vis,h+100)+u*reps
    else:
        ls=int(loopstart(t,p)); th=t[:ls]
        body=cutnl(th,h)+cutnl(th,h,True)+u*reps
    if suffix_kind=='box': body+='\\boxed{'+ans+'}'
    elif suffix_kind=='final': body+='Final Answer: \\boxed{'+ans+'}'
    elif suffix_kind=='blank': body+='\n\\boxed{'+ans+'}'
    elif suffix_kind=='close': body+='</think>\n\n'
    return r['prompt']+body, dict(id=r['id'],phase=phase,suf=suffix_kind,p=p,unit=u,ans=ans)
spec=[('g11','intermediate_algebra_1048','P','box'),('g11','intermediate_algebra_917','P','box'),('g11','probability_75','P','box'),('g11','geometry_727','P','box'),('g11','gsm8k_train_4478','P','box'),('g10','gsm8k_train_6359','P','box'),
      ('g11','intermediate_algebra_917','P','final'),('g11','gsm8k_train_4478','P','final'),('g11','probability_75','P','blank'),('g10','gsm8k_train_6359','P','blank'),
      ('g11','number_theory_756','T','close'),('g11','intermediate_algebra_848','T','close'),('g11','prealgebra_1204','T','close')]
S=[mk(*s) for s in spec]
for t,m in S: print(m['id'][-26:],m['phase'],m['suf'],m['p'],len(t),len(tok.encode(t).ids),repr(m['unit'])[:150])
print(sum(len(json.dumps(t)) for t,m in S))
