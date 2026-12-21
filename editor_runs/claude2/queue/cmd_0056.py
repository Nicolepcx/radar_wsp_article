# v4: same detector + ceiling, column = cleaned </think> direction (zero effect on 400 frequent tokens), 0.70 nats/unit
TH=248069
freq2=[t for t in freq if t!=TH]
C=torch.cat([GE[freq2],(GE.mean(0))[None,:]],0); v=GE[TH]-GE.mean(0)
sol=torch.linalg.lstsq(C.T,v[:,None]).solution[:,0]; tc=v-C.T@sol
colT=((0.70/float(GE[TH]@tc/0.28))*tc).float()
dl=(GE@colT.double())/0.28
print('kept',float(tc.norm()/v.norm()),'col norm',float(colT.norm()),{k:round(float(dl[t]),4) for k,t in {'</think>':TH,'Final':FINAL,'\\n':198,'.':tok.encode('.').ids[0],'Wait':13784,'<think>':tok.encode('<think>').ids[0],'<|im_end|>':248046}.items()},'std',float(dl.std()))
print('top raised',[(tok.decode([int(j)]),round(float(dl[j]),2)) for j in torch.argsort(-dl)[:8]])
for n_ in edited(): drop_edit(n_)
Wg=Wg0.clone(); Wu=Wu0.clone(); Wd=Wd0.clone()
Wg[SA]=6.0*Grow; Wu[SA]=Srow; Wd[:,SA]=colT
Wg[SB]=6.0*(Srow-0.9*Wu0[66]); Wu[SB]=Grow; Wd[:,SB]=-colT
save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
torch.save(colT,os.path.join(WORK,'v4_col.pt')); print(edited())
open(os.path.join(WORK,'notes.md'),'a').write("- pass 33 (GEN edited-only v3, DEV, 16384): 34.4 pct (gsm 46.9, math 21.9; cut 53.1) vs round-1 31.2 on same seeds: paired +3.1pp se 4.4 (5 w->r, 3 r->w). Run-on lines gone (1 vs 4). Detector fires (line-initial Final in 30/64 answers, up to 2076 lines) but Final does NOT commit: 'Final check/conclusion/calculation' lines continue deliberation; no boxed after think in those. w->r cases have no Final lines. v3 NOT kept.\n- EDIT v4: same slots/rows as v3, column = cleaned </think> direction, 0.70 nats/unit (WORK/v4_col.pt). Test edited-only on DEV.\n")
