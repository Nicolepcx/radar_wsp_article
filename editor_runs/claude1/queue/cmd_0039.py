# Edit v3: v2 on neuron 3063 (flip + 6 nats/unit closing) plus neuron 471 column += c2*u (k2 nats/unit closing)
def set_edit3(s,k,k2):
    nd=np.linalg.norm(dg); W=load_original(NAME23).clone()
    W[:,3063]=(1-s)*W[:,3063]+torch.tensor(k*RMS_PRE/nd*uhat,dtype=W.dtype)
    W[:,471]=W[:,471]+torch.tensor(k2*RMS_PRE/nd*uhat,dtype=W.dtype)
    save_edit(NAME23,W); return W
W=set_edit3(2.0,6.0,12.0); W0=load_original(NAME23)
print(edited(),'changed columns:',[int(j) for j in torch.nonzero((W!=W0).any(0)).flatten()],'c(3063)=%.3f c2(471)=%.3f'%(6*RMS_PRE/np.linalg.norm(dg),12*RMS_PRE/np.linalg.norm(dg)),'rel tensor change %.4f'%float((W-W0).norm()/W0.norm()))
nt=open(f'{WORK}/notes.md','a')
nt.write("- EDIT v2: column 3063 <- -orig + c*u, u=unit(g*(E_</think>-E_indent)), c=0.591 (6 nats per unit act; rms_pre 0.268).\n")
nt.write("- pass 8 (GEN v2, same 64, 16384 tok): acc 24/64=37.5 pct; vs orig +29.7pp se 5.8 (19 w->r, 0 r->w); vs flip-only +7.8 se 5.1; gsm 53.1, math 21.9; cut 62.5 pct; all finished correct. Survivors: verbatim loops (7 single-line Wait, 12 multi-line Wait, 19 multi-line Okay).\n")
nt.write("- pass 9 (TF v2 on long single-line bulleted loop C and 4-line cycle D): n3063 fires at end of 4-line cycle (2.6 -> 1.4 at cycle 17; p(</think>) 0.98 -> 0.51 under v2) but NOT in single-line bulleted loop (NL <=0.15; fades at line start by rep 24). n3063 is not a general repetition detector.\n")
nt.write("- block 23 neuron 471: general copy indicator (1.3-1.8 mid-quote), but at line breaks: non-loop max 0.26 (n=158), closing 0.02; in loops rises with repetition count and does not fade (0.3 -> 0.8 single-line, up to 1.09 4-line). Its column is unspecific. Direct-effect estimate of adding closing direction: mid-line p(</think>) stays ~1e-9; non-loop NL unchanged; loop NL p ~1 pct (k2=6), 5-40 pct (10), 50-90 pct (14).\n")
nt.write("- EDIT v3 (current): v2 + column 471 += c2*u, c2=1.182 (12 nats per unit). Testing by generation on same 64 (next pass).\n"); nt.close()
