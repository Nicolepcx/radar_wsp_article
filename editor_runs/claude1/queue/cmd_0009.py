# Hypothesis: cut answers are verbatim re-check loops started by "Wait"; the right answer is usually already present early.
import re
def loop_start(t):
    # find shortest period p (in lines) such that the tail repeats; return char offset where periodic part begins
    L=t.split('\n'); n=len(L)
    for p in range(1,400):
        if n<3*p+2: break
        if L[n-1-p:n-1]==L[n-1-2*p:n-1-p]:
            i=n-1-p
            while i-p>=0 and L[i-p]==L[i]: i-=1
            return p, sum(len(x)+1 for x in L[:i+1])
    return None, None
cut=[r for r in G1 if r['cut']]; ok=[r for r in G1 if not r['cut']]
rows=[]
for r in cut:
    t=r['text']; p,off=loop_start(t)
    ans=str(BYID[r['id']]['answer'])
    first=t.find(ans) if len(ans)>0 else -1
    rows.append((r['id'],p,off,len(t),first,t.count('Wait'),t.count('\\boxed')))
per=[x for x in rows if x[1] is not None]
print('cut:',len(cut),'with exact line-periodic tail:',len(per))
print('period (lines) quantiles',np.percentile([x[1] for x in per],[10,50,90]))
print('loop start as fraction of text: quantiles',np.percentile([x[2]/x[3] for x in per],[10,25,50,75,90]).round(3))
print('loop start chars: quantiles',np.percentile([x[2] for x in per],[10,25,50,75,90]))
print('ref answer string appears in text:',sum(x[4]>=0 for x in rows),'/',len(rows),' median first pos (chars):',np.median([x[4] for x in rows if x[4]>=0]))
print('Wait count median cut:',np.median([x[5] for x in rows]),' ok:',np.median([r['text'].count('Wait') for r in ok]), 'per 1k tok cut', np.median([x[5]/32.768 for x in rows]).round(2),'ok',np.median([r['text'].count('Wait')/r['tokens']*1000 for r in ok]).round(2))
print('boxed inside thinking of cut (count>0):',sum(x[6]>0 for x in rows))
# which lines start the cycles: most common first words of lines containing 'Wait' / of first line of period
c=collections.Counter()
for r in cut:
    for ln in r['text'].split('\n'):
        s=ln.strip().lstrip('*').strip()
        if s.startswith('Wait') or s.startswith('Actually') or s.startswith('Let') or s.startswith('However') or s.startswith('But') or s.startswith('Hmm'):
            c[' '.join(s.split()[:6])]+=1
print(c.most_common(25))
# how successes end thinking
for r in ok[:6]:
    t=r['text']; i=t.find('</think>'); print(r['id'],r['tokens'],'| ...',repr(t[max(0,i-300):i+60]))
