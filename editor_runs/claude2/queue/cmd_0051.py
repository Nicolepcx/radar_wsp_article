# Are no-newline (within-line) loop tails new? how do they start in edited texts? any 'Final' near onset?
def tailtype(r):
    t=r['text'][-3000:]
    return 'noNL' if t.count('\n')<=1 else 'lines'
for nm,gset in (('orig',go),('edit',ge)):
    c=collections.Counter((cls(r),tailtype(r)) for r in gset if r['cut']); print(nm,dict(c))
def onset(t):
    # start of the last newline-free stretch
    j=t.rfind('\n'); return j
k=0
for r in ge:
    if r['cut'] and tailtype(r)=='noNL':
        t=r['text']; j=onset(t); line=t[j+1:]
        allF=[m.start() for m in re.finditer('Final',t)]
        print('---',r['id'][-22:],'orig:',cls(eo[r['id']]),'| last line starts @',j,'of',len(t),'len',len(line),'| #"Final" anywhere',len(allF),'| in last line',line.count('Final'),'final:',line.lower().count('final'))
        if k<6:
            print('   BEFORE last line:',repr(t[max(0,j-260):j+1])); print('   LINE START:',repr(line[:260])); k+=1
