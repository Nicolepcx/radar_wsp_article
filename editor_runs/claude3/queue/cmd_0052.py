# Record confirmation; texture of failing W1 reasoning; what follows "Let's" in cut vs finished W1 reasoning
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 8 = forward pass #6 (generation BOTH on D2, unseen; W1)
- original 3/64 = 4.7% (gsm 2/32, math 1/32; cut 97%) ; edited 26/64 = 40.6% (gsm 19/32 = 59.4%, math 7/32 = 21.9%; cut 53%, wrong 4).
- paired diff +35.9 +- 6.4 pp, wrong->right 24, right->wrong 1.  W1 CONFIRMED on unseen problems.
- attention check: induction-head total mass on earlier copies rises with cycle number (L15H7 .25->.81) while most-recent-copy mass is flat => lock-in feedback is internal to attention; no lock-in edit pursued.
""")
def second_words(texts):
    c=collections.Counter()
    for t in texts:
        for l in line_stats(t):
            m=re.match(r"Let's (\S+)( \S+)?",l)
            if m: c[m.group(1).strip('.,:')]+=1
    return c
sc=second_words(cut_t); sf=second_words(fin_t); nc_=sum(sc.values()); nf_=sum(sf.values())
print("after Let's (cut pre-loop, share | finished, share):")
for w,_ in (sc+sf).most_common(16): print('   %-12s %.3f | %.3f'%(w, sc[w]/nc_, sf[w]/nf_))
for r in [r for r in G7 if iscut(r) and '_loop' in r and r['source']=='gsm8k'][3:6]:
    pre=tok.decode(r['_ids'][:r['_loop'][1]]); k=int(len(pre)*0.6)
    print('-'*80); print(r['id'],'ref',BYID[r['id']]['answer'],'onset',r['_loop'][1]); print(pre[k:k+520].replace('\n','\\n'))
