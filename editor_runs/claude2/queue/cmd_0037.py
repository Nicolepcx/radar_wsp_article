# Inspect loop units of non-Wait / multi-line cut tails to pick short representatives
for nm,g in [('g11',g11),('g10',g10)]:
    for r in g:
        c=cls(r)
        if not c.startswith('cut'): continue
        t=r['text']; p=period(t)
        if p==0: continue
        L=t.split('\n')[:-1]; unitL=L[-p:]; ind=max(len(x)-len(x.lstrip()) for x in unitL)
        wait=all((x.lstrip().startswith('Wait') or x.strip()=='') for x in unitL)
        if ind==0 and not (p==1 and wait):
            u_='\n'.join(unitL)+'\n'
            print(nm,r['id'][-22:],c,'p',p,'ntok',len(tok.encode(u_).ids),'|',repr(u_[:230]))
