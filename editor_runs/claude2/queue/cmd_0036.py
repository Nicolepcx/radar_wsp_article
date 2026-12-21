# Coverage estimate: shapes of loop tails in round-1 model's cut answers (g10+g11)
cnt=collections.Counter(); ex=[]
for nm,g in [('g11',g11),('g10',g10)]:
    for r in g:
        c=cls(r)
        if not c.startswith('cut'): continue
        t=r['text']; p=period(t); L=t.split('\n')[:-1]
        if p==0: shape='nonperiodic'
        else:
            unitL=L[-p:]; ind=max(len(x)-len(x.lstrip()) for x in unitL); blank=any(x.strip()=='' for x in unitL)
            wait=all((x.lstrip().startswith('Wait') or x.strip()=='') for x in unitL)
            shape=('indent' if ind>0 else 'flat')+('_p1' if p==1 else ('_p2-3' if p<=3 else '_p4+'))+('_wait' if wait else '_other')
        cnt[(c,shape)]+=1
for k_,v_ in sorted(cnt.items()): print(k_,v_)
tot=sum(cnt.values()); flat_short=sum(v_ for (c,s),v_ in cnt.items() if s.startswith('flat_p1') or s.startswith('flat_p2-3'))
print('total cut',tot,'of 128; flat short-period loops',flat_short,'; of which post',sum(v_ for (c,s),v_ in cnt.items() if c=='cut_post' and (s.startswith('flat_p1') or s.startswith('flat_p2-3'))))
open(os.path.join(WORK,'notes.md'),'a').write("- gen attempts (passes 9,10,12) failed at vLLM engine start (GPU full), not charged. pass 11 (TF edited v2 c=0.085): flat Wait loop: neuron 2.6,11.4,15.5,17.9,19.0 at reps 4-8, Final lp -11.9,-6.5,-3.9,-2.4,-1.7; indented bullet loop NOT detected (0.5-0.8); control: max 1.24, NL max 0.08, mean dlogp -0.005/token.\n")
