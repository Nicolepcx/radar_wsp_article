# Control text: new neuron at newlines; overall stats. Plus grader behaviour around multiple </think>
i=2; n=int(v7[i].sum())
print('text2 newline acts:',[(t,round(float(c23[i,t,sstar]),2)) for t in range(n) if tk7[i,t] in (NL,NN)])
allv=c23[:,:,sstar][v7]; print('all tokens pctl 1/50/99/max',np.percentile(allv,[1,50,99,100]).round(2))
print('text2 max',c23[2,:n,sstar].max().round(2),'at',tok.decode([int(tk7[2,int(c23[2,:n,sstar].argmax())])]),'| text2 max Final lp change n/a; top Final lp in text2:',max(lp7(2,t)[FINAL] for t in range(n)).round(1))
t_=[t for t in range(int(v7[1].sum())) if tok.decode([int(tk7[1,t])])=='}$'][-2:]; print('post-phase after boxed }$:',[(t,[f"{tok.decode([int(k)])!r}:{v:.2f}" for k,v in zip(k7i[1,t,:4],k7l[1,t,:4])],round(float(lp7(1,t)[EOS]),1)) for t in t_])
# grader: texts with >=2 </think>: where is the last boxed relative to closes, and what was extracted
import re
g11o=rd(os.path.join(R1,'gen_11_original.jsonl'))
for nm,g in [('g11',g11),('g10',g10),('g11o',g11o)]:
    for r in g:
        t=r['text']
        if t.count('</think>')>=2 and '\\boxed' in t:
            first=t.find('</think>'); last=t.rfind('</think>'); b=[m.start() for m in re.finditer(r'\\boxed',t)]
            mid=[x for x in b if first<x<last]; aft=[x for x in b if x>last]
            if mid: print(nm,r['id'][-18:],'cut',r['cut'],'boxed: think',sum(x<first for x in b),'mid',len(mid),'after-last',len(aft),'extracted',r['extracted'],'correct',r['correct'])
