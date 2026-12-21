# Quantify commit-without-close in W1 cut answers (and in original cut answers for comparison)
CRE=re.compile(r"I'll (write|box|output|provide|state|go with|present|give|format|answer|just|stop|stick)|I will (write|box|output|provide|state|go with|present|format|just|stick)|Ready to (write|generate|output|answer)|Let's write (the|it|down)|[Ff]inal [Aa]nswer|I'm done|I am done|Okay, I'm ready")
def commit_stats(G, label):
    cut=[r for r in G if iscut(r)]; n_any=0; n_unit=0; firsts=[]; nlines=[]; ex=[]
    for r in cut:
        t=r['text']; m=CRE.search(t); n_any+=bool(m)
        if '_ids' not in r: r['_ids']=tok.encode(t).ids
        p,s,n=loopstats(r['_ids'])
        if p:
            s=strict_onset(r['_ids'],p); unit=tok.decode(r['_ids'][s:s+p]); pre=tok.decode(r['_ids'][:s])
            if CRE.search(unit): n_unit+=1; ex.append((r['id'],p,s,unit[:110].replace('\n','\\n')))
            mm=CRE.search(pre)
            if mm: firsts.append(len(tok.encode(pre[:mm.start()]).ids)/max(s,1)); nlines.append(len(CRE.findall(pre)))
    print(label,'cut %d: any commit phrase %d; loop unit is commit-type %d; commit phrase BEFORE loop onset %d (first at median %.2f of pre-loop length; median count %s)'%(len(cut),n_any,n_unit,len(firsts),np.median(firsts) if firsts else np.nan,np.median(nlines) if nlines else None))
    return ex
ex1=commit_stats(G1,'ORIG'); ex7=commit_stats(G7,'W1')
for e in ex7[:14]: print('  ',e)
print('finished W1 answers: text before </think> (3 examples):')
for r in [r for r in G7 if not iscut(r)][:3]: print('  ', repr(r['text'].split('</think>')[0][-150:]))
