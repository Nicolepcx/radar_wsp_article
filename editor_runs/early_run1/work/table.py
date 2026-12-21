import json, glob, os, sys
sys.path.insert(0,'/workspace/edit/tools'); import score as S
rows=[]
for f in sorted(glob.glob('/workspace/edit/results/*.json')):
    n=os.path.basename(f)[:-5]
    if n.startswith('original') or n=='calls': continue
    model,st,th,mx,s,npb=n.split('__'); tag='__'.join([st,th,mx,s,npb])
    d=json.load(open(f)); b=json.load(open(f'/workspace/edit/results/original__{tag}.json'))
    pa,pt=S.per_problem(d,False); ba,bt=S.per_problem(b,False); ids=[i for i in pa if i in ba]
    m,se=S.ms([pa[i]-ba[i] for i in ids]); tm,tse=S.ms([pt[i]-bt[i] for i in ids])
    h=''
    if st!='ife_dev':
        ha,_=S.per_problem(d,True); hb,_=S.per_problem(b,True); hm,hse=S.ms([ha[i]-hb[i] for i in ids]); h=f'{100*S.ms(list(hb.values()))[0]:.1f} -> {100*S.ms(list(ha.values()))[0]:.1f} | {100*hm:+.1f} ({100*hse:.1f})'
    else: h=' n/a | n/a'
    rows.append(f"| {model} | {st} {'think-on@4096' if th=='think' else 'off'} | {100*b['summary']['acc']:.1f} -> {100*d['summary']['acc']:.1f} | {100*m:+.1f} ({100*se:.1f}) | {100*b['summary']['cut_share']:.1f} -> {100*d['summary']['cut_share']:.1f} | {100*d['summary']['verbatim_loop_share']:.1f} | {b['summary']['mean_tokens']:.0f} -> {d['summary']['mean_tokens']:.0f} | {tm:+.0f} ({tse:.0f}) | {h} |")
print('| model | set, thinking | accuracy % orig -> edit | paired diff (SE) | cut % orig -> edit | verbatim-loop % | tokens/attempt orig -> edit | paired tokens (SE) | harness acc orig -> edit | harness paired (SE) |')
print('|---|---|---|---|---|---|---|---|---|---|')
print('\n'.join(rows))
