# Wire detector v2 (S=g471+0.5*g3063, alpha 6) -> Final direction, c=0.085; choose fresh DEV/FINAL problem sets
for n_ in edited(): drop_edit(n_)
ffin_t=torch.tensor(f_fin,dtype=torch.float32)
def build2(c_norm,lam=0.5,alpha=6.0,mu=1.6,slot=sstar,extra=None):
    Wg=Wg0.clone(); Wu=Wu0.clone(); Wd=Wd0.clone()
    Wg[slot]=alpha*(Wg0[471]+lam*Wg0[3063]); Wu[slot]=Wg0[66]-mu*Wu0[66]
    col=c_norm*ffin_t
    if extra is not None: col=col+extra
    Wd[:,slot]=col
    save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
build2(0.085)
chk=[(n_, float((load(n_)-load_original(n_)).abs().sum()), int(((load(n_)-load_original(n_)).abs().sum(dim=(1 if 'down' not in n_ else 0))>0).sum())) for n_ in edited()]
print(chk)
used_ids=set()
for k_,v_ in splits.items(): used_ids|=set(v_)
rng=np.random.RandomState(20261116)
gs=[i for i in prob if i.startswith('gsm8k') and i not in used_ids]; ms=[i for i in prob if i.startswith('math') and i not in used_ids]
gs=sorted(gs); ms=sorted(ms); rng.shuffle(gs); rng.shuffle(ms)
my={'DEV':gs[:32]+ms[:32],'FINAL':gs[32:64]+ms[32:64],'FINAL2':gs[64:96]+ms[64:96]}
json.dump(my,open(os.path.join(WORK,'splits2.json'),'w'))
open(os.path.join(WORK,'notes.md'),'a').write("- pass 6 (TF edited=probes): probe method (spare neuron gate=up=+-w gives w.m) validated err<=0.03. g471 (gate preact) = repetition signal; g66/u66 newline-ish. pass 7 (TF, AND neuron v1 S=g471+g2374-0.3u471): fires in loops (think 1.4,5,7.9,10.1; post 3.1..14.5), ~0.4 nats/unit on Final at c=0.057; after 'Final Answer: boxed' line in think p(</think>)=0.10; FALSE POSITIVE 11.5 at '3.  **' list header (due to g2374). pass 8 (TF probes x32): g3063/u3063 loop-specific for Wait loops, FP -2.5; v2 detector S=g471+0.5*g3063, alpha 6, up=g66-1.6u66: Wait loops 6-26, otherNL max 1.0, off max 1.8, FP -0.01; misses 'Remaining Money' loop.\n- EDIT v2: slot 1965 of layers.23.mlp: gate=6*(gate[471]+0.5*gate[3063]); up=gate[66]-1.6*up[66]; down col=c*unit((1+g)*(E_Final(18770)-mean E)); c=0.085. splits2.json: DEV/FINAL/FINAL2 (fresh, 32 gsm+32 math each).\n")
print(json.dumps(my['DEV']))
