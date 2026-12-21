# Edit v2: neuron 23/3063 column <- (1-s)*orig + c*u, u = unit vector of g*(E_</think> - E_indent); c set for k nats per unit activation (rms_pre 0.268 from pass-6 calibration)
RMS_PRE=0.25*(0.97*2/1.81); uhat=dg/np.linalg.norm(dg)
def set_edit2(s,k):
    c=k*RMS_PRE/np.linalg.norm(dg)
    W=load_original(NAME23).clone(); W[:,3063]=(1-s)*W[:,3063]+torch.tensor(c*uhat,dtype=W.dtype); save_edit(NAME23,W); return c,W
c,W=set_edit2(2.0,6.0)
newcol=W[:,3063].numpy(); R=(En*g_)@newcol/RMS_PRE
print('c=%.3f rms_pre=%.3f |new col|=%.3f (orig %.3f)'%(c,RMS_PRE,np.linalg.norm(newcol),np.linalg.norm(col)))
print('new column, nats per unit act: </think> %.2f indent %.2f Okay %.2f OK %.2f Wait %.2f nl %.2f ; vocab sd %.2f'%(R[248069],R[262],R[OK],R[ids[' OK'][0]],R[WAIT],R[198],R.std()))
o=np.argsort(-R)[:12]; print('top promoted:',[(tok.decode([int(i)]),round(float(R[i]),1)) for i in o]); o=np.argsort(R)[:8]; print('most suppressed:',[(tok.decode([int(i)]),round(float(R[i]),1)) for i in o])
open(f'{WORK}/notes.md','a').write("""- pass 6 (TF edited, flip s=2, same texts as pass 5): dlog-odds(' Okay') at line starts = 1.81 nats x activation of n3063 (corr 0.995, 19 positions); p(Okay) at 2nd-5th repeat 0.02-0.03 -> 0.35-0.73; non-loop tokens mean|dlogp| 0.008 (text A, n=740), 0.014 (text B); closings unchanged.
- pass 7 (GEN edited flip s=2, DIAG 32 gsm + 32 math, 16384 tok): acc 19/64=29.7% vs original 7.8% same problems/seeds: paired diff +21.9pp se 6.1 (16 w->r, 2 r->w); gsm +37.5 se 9.8; math +6.2 se 6.2. cut 70%. All finished correct. Remaining cut: 42/45 periodic; many are now 'Okay'-loops (Okay said, no </think>).
- also: block 20 neuron 1111 tracks repetition too and writes +Okay (weak opposing push). Real loops: 98/113 Wait-led, 2/113 contain Okay.
- EDIT v2: column 3063 <- -orig + c*u, u=unit(g*(E_</think>-E_indent)), c=%.3f (6 nats/unit). Testing in pass 8 on same 64.
"""%c)
