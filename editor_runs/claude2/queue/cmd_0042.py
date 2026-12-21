# Risk proxy: verbatim / near-copy lines in healthy (correct, uncut) round-1-model answers vs cut answers
import difflib
def rep_stats(t):
    L=[x.strip() for x in t.split('\n') if x.strip()!='']
    ver=0; near=0; streak=0; maxstreak=0
    for i,x in enumerate(L):
        prev=L[max(0,i-6):i]
        v = x in prev and len(x)>8
        nr = (not v) and len(x)>12 and any(difflib.SequenceMatcher(None,x,y).ratio()>0.85 for y in prev[-3:])
        ver+=v; near+=nr
        streak = streak+1 if v else 0; maxstreak=max(maxstreak,streak)
    return len(L),ver,near,maxstreak
rows=[]
for nm,g in [('g11',g11),('g10',g10)]:
    for r in g:
        n,ver,near,ms=rep_stats(r['text']); rows.append(dict(c=cls(r),n=n,ver=ver,near=near,maxstreak=ms))
dfr=pd.DataFrame(rows)
print(dfr.groupby('c').agg(n_ans=('n','size'),lines=('n','median'),ver_med=('ver','median'),ver_any=('ver',lambda s:(s>0).mean()),near_med=('near','median'),near_any=('near',lambda s:(s>0).mean()),streak_med=('maxstreak','median'),streak_ge3=('maxstreak',lambda s:(s>=3).mean())).round(2))
ok=dfr[dfr.c=='ok']; print('ok answers: verbatim-repeat lines per answer distribution',np.percentile(ok.ver,[25,50,75,90,100]),'near',np.percentile(ok.near,[25,50,75,90,100]),'maxstreak',np.percentile(ok.maxstreak,[50,75,90,100]))
