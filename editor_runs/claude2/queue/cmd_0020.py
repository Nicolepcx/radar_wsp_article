# Build probe edit: spare block-23 neurons report linear functionals w.m for w in gate/up rows of 471,3063,16,66
P23='model.language_model.layers.23.mlp.'
Wg0=load_original(P23+'gate_proj.weight').clone(); Wu0=load_original(P23+'up_proj.weight').clone(); Wd0=load_original(P23+'down_proj.weight').clone()
print(Wg0.shape,Wu0.shape,Wd0.shape)
A=a23[valid]; coln=Wd0.norm(dim=0).numpy()
imp=np.abs(A).mean(0)*coln; mxc=np.abs(A).max(0)*coln
order=np.argsort(mxc)
spare=[int(j) for j in order[:40] if j not in (471,3063,16,66)][:24]
print('spares',spare[:24]); print('their max|act|*col',mxc[spare].round(4)[:24],'median over all',np.median(mxc).round(3))
print('n16/n66 off-NL act pctl',[np.percentile(a23[valid&~((tk==NL)|(tk==NN))][:,j],[1,50,99]).round(2) for j in (16,66)],'at NL',[np.percentile(a23[(tk==NL)|(tk==NN)][:,j],[1,50,99]).round(2) for j in (16,66)])
print('row norms gate/up',{j:(round(float(Wg0[j].norm()),2),round(float(Wu0[j].norm()),2)) for j in (471,3063,16,66)})
Wg=Wg0.clone(); Wu=Wu0.clone(); Wd=Wd0.clone()
probes={}
k=0
for j in (471,3063,16,66):
    for nm,w in (('gate',Wg0[j]),('up',Wu0[j])):
        for sgn in (1,-1):
            s=spare[k]; k+=1
            Wg[s]=sgn*w; Wu[s]=sgn*w; Wd[:,s]=0
            probes[(j,nm,sgn)]=s
save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
import pickle; pickle.dump(probes,open(os.path.join(WORK,'probes.pkl'),'wb'))
print(probes); print(edited())
open(os.path.join(WORK,'notes.md'),'a').write("- TF passes 1-4 failed (file ref unsupported; OOM x3: ~2.3MB/padded token, ~1.2GiB free) not charged. Pass 5 (TF round-1 model, 3 compact synthetic-loop texts, 862 tok): final norm is x/rms*(1+w). In think AND post loops n471 ramps 0.35->0.75, </think> lp -14->-5, Wait ~-0.1; phase-blind. Bare backslash at line start does not lead to boxed; 'Final' -> ' Answer' -> ': $\\\\boxed' (0.93). n471 is 1.2-1.3 mid-formula copy => Final push on col 471 unusable (mid-line Final lp -0.8 at strength 2). No clean loop-linestart neuron in b22/b23; n16,n66 = newline neurons (6-8 at NL).\n- Plan: AND neuron (newline x repetition signal) in spare b23 neuron; pass 6 = probe pass (spare neurons gate=up=+-w report w.m for gate/up rows of 471,3063,16,66).\n")
