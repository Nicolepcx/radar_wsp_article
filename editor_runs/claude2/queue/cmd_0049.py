# Why did the edit hurt? classify edited vs original answers; inspect right->wrong cases
import collections,re
def rd(p): return [json.loads(l) for l in open(p)]
go=rd(os.path.join(WORK,'gen_32_original.jsonl')); ge=rd(os.path.join(WORK,'gen_32_edited.jsonl'))
def cls(r):
    t=r['text']; closed='</think>' in t
    if r['cut']: return 'cut_post' if closed else 'cut_think'
    if r['correct']: return 'ok'
    return 'wrong' if r['extracted'] not in (None,'') else 'noans'
print('orig',collections.Counter(cls(r) for r in go)); print('edit',collections.Counter(cls(r) for r in ge))
eo={r['id']:r for r in go}
def nfinal(t): return len(re.findall(r'(?m)^\s*Final',t))
print('Final-line counts: orig median/max',np.median([nfinal(r['text']) for r in go]),max(nfinal(r['text']) for r in go),'| edited median/max',np.median([nfinal(r['text']) for r in ge]),max(nfinal(r['text']) for r in ge))
print('transition table (orig -> edited):',collections.Counter((cls(eo[r['id']]),cls(r)) for r in ge))
k=0
for r in ge:
    o=eo[r['id']]
    if o['correct'] and not r['correct']:
        t=r['text']; i=t.find('</think>'); first=re.search(r'(?m)^\s*Final',t)
        print('---',r['id'][-22:],cls(r),'tok',r['tokens'],'orig tok',o['tokens'],'nFinal',nfinal(t),'nclose',t.count('</think>'),'boxed',t.count('\\boxed'),'think_end',i,'firstFinal@',first.start() if first else None)
        if first and k<5:
            s=first.start(); print('   BEFORE:',repr(t[max(0,s-220):s])); print('   AFTER :',repr(t[s:s+330])); k+=1
        print('   TAIL:',repr(t[-200:]))
