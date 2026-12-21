import json, sys, itertools
sys.path.insert(0,'/workspace/edit/tools'); import score as S
def pooled(model, sets=('math_train','math_val'), tag='nothink__4096__s4__n100', base_tag=None):
    da=[];dh=[];dt=[]
    for s in sets:
        d=json.load(open(f'/workspace/edit/results/{model}__{s}__{tag}.json')); b=json.load(open(f'/workspace/edit/results/original__{s}__{base_tag or tag}.json'))
        pa,pt=S.per_problem(d,False); ba,bt=S.per_problem(b,False); ha,_=S.per_problem(d,True); hb,_=S.per_problem(b,True)
        for i in pa: da.append(pa[i]-ba[i]); dt.append(pt[i]-bt[i]); dh.append(ha[i]-hb[i])
    return len(da), S.ms(da), S.ms(dt), S.ms(dh)
if __name__=='__main__':
    for m in sys.argv[1:]:
        n,a,t,h=pooled(m); print(f'{m}: n={n} acc {100*a[0]:+.1f} (SE {100*a[1]:.1f})  tokens {t[0]:+.0f} (SE {t[1]:.0f})  harness {100*h[0]:+.1f} (SE {100*h[1]:.1f})')
