import json, sys, collections, re, statistics
def load(m,s='math_train'): return [json.loads(l) for l in open(f'/workspace/edit/results/{m}__{s}__nothink__4096__s4__n100_full.jsonl')]
s=sys.argv[2] if len(sys.argv)>2 else 'math_train'
B=load('original',s); Ed=load(sys.argv[1],s)
for nm,R in (('orig',B),('edit',Ed)):
    fin=[r for r in R if not r['cut']]; cut=[r for r in R if r['cut']]
    w=lambda r: len(re.findall(r'\b[Ww]ait\b',r['text']))
    print(nm,'n',len(R),'fin',len(fin),'acc|fin %.3f'%(sum(r['correct'] for r in fin)/len(fin)),'fin tokens median',statistics.median(r['tokens'] for r in fin),'mean %.0f'%statistics.mean(r['tokens'] for r in fin),
          '| Wait/1k tok: %.2f'%(1000*sum(w(r) for r in R)/sum(r['tokens'] for r in R)),'share attempts with Wait %.2f'%(sum(w(r)>0 for r in R)/len(R)),
          'no-pred finished',sum(r['pred'] is None for r in fin), 'verbatim',sum(r['verbatim_loop_end'] for r in R))
# transitions per problem
pb=collections.defaultdict(list); pe=collections.defaultdict(list)
for r in B: pb[r['id']].append(r)
for r in Ed: pe[r['id']].append(r)
tr=collections.Counter()
for k in pb:
    cb=sum(x['cut'] for x in pb[k]); 
    grp='never-cut' if cb==0 else ('always-cut' if cb==4 else 'mixed')
    tr[grp,'n']+=1; tr[grp,'acc_orig']+=sum(x['correct'] for x in pb[k])/4; tr[grp,'acc_edit']+=sum(x['correct'] for x in pe[k])/4; tr[grp,'cut_edit']+=sum(x['cut'] for x in pe[k])/4
for g in ('never-cut','mixed','always-cut'):
    n=tr[g,'n']; print(g,'problems',n,'acc orig %.3f edit %.3f'%(tr[g,'acc_orig']/n,tr[g,'acc_edit']/n),'cut share edit %.2f'%(tr[g,'cut_edit']/n))
