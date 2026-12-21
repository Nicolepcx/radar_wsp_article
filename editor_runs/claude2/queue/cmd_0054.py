# Build v3: swapped detector (slot 1965) + ceiling neuron (slot 3109) with a column cleaned of frequent-token effects
cntT=collections.Counter()
for r in go[:48]: cntT.update(tok.encode(r['text'][:9000]).ids)
freq=[t for t,_ in cntT.most_common(420) if t!=FINAL][:400]
print('frequent set includes newline/period:',198 in freq,271 in freq,tok.encode('.').ids[0] in freq,'| sample',[tok.decode([t]) for t in freq[:12]])
GE=E*G                                  # logit read-out rows
C=torch.cat([GE[freq],(GE.mean(0))[None,:]],0)      # constraints: zero change on frequent tokens and on the mean
v=GE[FINAL]-GE.mean(0)
sol=torch.linalg.lstsq(C.T,v[:,None]).solution[:,0]   # closed-form least squares: component of v inside span(C)
fc=v-C.T@sol; print('kept fraction of norm',float(fc.norm()/v.norm()),'max |C fc|',float((C@fc).abs().max()))
per_unit=float(GE[FINAL]@fc/0.28)          # nats on Final per unit activation per unit scale
scale=0.70/per_unit; col=(scale*fc).float(); print('col norm',float(col.norm()),'(old 0.085)')
dl=(GE@col.double())/0.28; dlc=dl-dl.mean()
print({k:round(float(dl[t]),4) for k,t in {'Final':FINAL,'\\n':198,'\\n\\n':271,'.':tok.encode('.').ids[0],'</think>':248069,'Wait':13784,' final':tok.encode(' final').ids[0],' Final':tok.encode(' Final').ids[0]}.items()},'vocab mean',float(dl.mean()),'std',float(dl.std()))
top=torch.argsort(-dl)[:8]; print('top raised',[(tok.decode([int(j)]),round(float(dl[j]),2)) for j in top])
for n_ in edited(): drop_edit(n_)
SA,SB=1965,3109
Wg=Wg0.clone(); Wu=Wu0.clone(); Wd=Wd0.clone()
Srow=Wg0[471]+0.5*Wg0[3063]; Grow=Wg0[66]-1.6*Wu0[66]
Wg[SA]=6.0*Grow; Wu[SA]=Srow; Wd[:,SA]=col
Wg[SB]=6.0*(Srow-0.9*Wu0[66]); Wu[SB]=Grow; Wd[:,SB]=-col
save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
torch.save(col,os.path.join(WORK,'v3_col.pt'))
print(edited(),'orig col norms of slots',float(Wd0[:,SA].norm()),float(Wd0[:,SB].norm()))
open(os.path.join(WORK,'notes.md'),'a').write("- pass 32 (GEN both, DEV 64, 16384 tok, v2 c=0.085): round-1 31.2 pct (gsm 43.8, math 18.8; cut 56.2), edited 18.8 pct (gsm 31.2, math 6.2; cut 78.1); paired -12.5pp se 5.7; 3 w->r, 11 r->w. CAUSE: 30/64 edited answers end in a newline-free runaway line (4/64 for round-1). v2 column had +0.26 nats/unit on newline (rank 84 of vocab), neuron is -8..-39 during mid-line copy => newline -2..-10 nats. Also 3 runaway 'Final ...' line loops (up to 2666 lines).\n- EDIT v3: slot 1965: gate=6*(gate[66]-1.6*up[66]), up=gate[471]+0.5*gate[3063], col=+colc; slot 3109 (ceiling): gate=6*(gate[471]+0.5*gate[3063]-0.9*up[66]), up=gate[66]-1.6*up[66], col=-colc; colc = Final direction projected to zero logit change on 400 most frequent tokens + mean, scaled to 0.70 nats/unit on Final (WORK/v3_col.pt). Offline: loops 17-25 (capped), off-NL median 0.\n")
