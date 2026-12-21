# W1 outputs: which line openers are over-represented in still-failing reasoning (pre-loop) vs finished reasoning?
def opener_counts(texts):
    c=collections.Counter(); n=0
    for t in texts:
        L=line_stats(t); n+=len(L); c.update(l.split()[0].strip('*,:.()"') for l in L if l.split())
    return c,n
fin_t=[r['text'].split('</think>')[0] for r in G7 if not iscut(r)]
cut_t=[tok.decode(r['_ids'][:r['_loop'][1]]) for r in G7 if iscut(r) and '_loop' in r]
cf,nf=opener_counts(fin_t); cc,nc=opener_counts(cut_t)
print('lines: finished %d (n=%d answers, %.0f lines/answer), cut-preloop %d (n=%d, %.0f lines/answer)'%(nf,len(fin_t),nf/len(fin_t),nc,len(cut_t),nc/len(cut_t)))
rows=[(w, cc[w]/nc, cf[w]/nf, (cc[w]/nc+1e-4)/(cf[w]/nf+1e-4)) for w in set(list(cc)+list(cf)) if cc[w]+cf[w]>=150]
for w,a,b,ratio in sorted(rows,key=lambda x:-x[3])[:16]: print('  over in cut: %-12s cut %.3f fin %.3f ratio %.2f'%(w,a,b,ratio))
for w,a,b,ratio in sorted(rows,key=lambda x:x[3])[:8]: print('  over in fin: %-12s cut %.3f fin %.3f ratio %.2f'%(w,a,b,ratio))
# question-lines and 'again'/'re-' rates
def rate(texts, pat): 
    tot=sum(len(line_stats(t)) for t in texts); return sum(len(re.findall(pat,t)) for t in texts)/tot
for name,pat in (('question lines',r'\?\s*\n'),('again',r'\bagain\b'),('re-read/check',r're-?(read|check|evaluate|consider|examine)'),('Maybe',r'\bMaybe\b'),('But',r'\bBut\b'),('However',r'\bHowever\b'),('Actually',r'\bActually\b'),('confus',r'confus'),('Hmm',r'\bHmm')):
    print('  per line: %-16s cut %.3f fin %.3f'%(name, rate(cut_t,pat), rate(fin_t,pat)))
