# Final bookkeeping: held-out paired stats by source, remaining failure anatomy, confirm saved edit, write notes
GO=[json.loads(l) for l in open(f'{WORK}/gen_11_original.jsonl')]; GE=[json.loads(l) for l in open(f'{WORK}/gen_11_edited.jsonl')]; GOd={r['id']:r for r in GO}
print('all  : orig %.3f edit %.3f diff %.3f se %.3f w->r %d r->w %d'%paired(GE,GOd))
for s_ in ('gsm8k','math'): print(s_,': orig %.3f edit %.3f diff %.3f se %.3f w->r %d r->w %d'%paired([r for r in GE if r['source']==s_],GOd))
ce=[r for r in GE if r['cut']]; fe=[r for r in GE if not r['cut']]
print('edited: finished %d (correct %d, wrong %d, no answer %d), tokens median %d; cut %d of which thinking closed %d, still in thinking %d'%(len(fe),sum(r['correct'] for r in fe),sum(r['failure']=='wrong_answer' for r in fe),sum(r['failure']=='no_answer_finished' for r in fe),np.median([r['tokens'] for r in fe]),len(ce),sum('</think>' in r['text'] for r in ce),sum('</think>' not in r['text'] for r in ce)))
bad=[r for r in fe if not r['correct']]; print('finished-not-correct: reference string present in thinking: %d of %d ; thinking chars median %d'%(sum(str(BYID[r['id']]['answer']) in r['text'][:r['text'].find('</think>')] for r in bad),len(bad),np.median([r['text'].find('</think>') for r in bad])))
print('original: finished %d, all correct %s'%(sum(not r['cut'] for r in GO),all(r['correct'] for r in GO if not r['cut'])))
W=load(NAME23); W0=load_original(NAME23); ch=[int(j) for j in torch.nonzero((W!=W0).any(0)).flatten()]
print('saved edits:',edited(),'changed columns',ch)
for j in ch:
    dcol=(W[:,j]-W0[:,j]).numpy(); print('  col %d: |orig| %.3f |new| %.3f ; new = a*orig + c*u with a=%.3f c=%.3f (residual %.1e)'%(j,W0[:,j].norm(),W[:,j].norm(),float((W[:,j]@W0[:,j])/(W0[:,j]@W0[:,j]))-float((uhat@W0[:,j].numpy())*((W[:,j].numpy()-(-1 if j==3063 else 1)*W0[:,j].numpy())@uhat)/(W0[:,j]@W0[:,j])), float((W[:,j].numpy()-(-1 if j==3063 else 1)*W0[:,j].numpy())@uhat), float(np.linalg.norm(W[:,j].numpy()-(-1 if j==3063 else 1)*W0[:,j].numpy()-((W[:,j].numpy()-(-1 if j==3063 else 1)*W0[:,j].numpy())@uhat)*uhat))))
nt=open(f'{WORK}/notes.md','a')
nt.write("- pass 11 (GEN both, HELD 64 untouched, 32768 tok): original 4.7 pct (gsm 6.2, math 3.1; cut 96.9 pct), edited v3 50.0 pct (gsm 65.6, math 34.4; cut 39.1 pct; 5 wrong, 2 no answer). Paired diff +45.3pp se 6.3; 29 w->r, 0 r->w.\n")
nt.write("- FINAL: submit v3. layers.23.mlp.down_proj.weight: col 3063 <- -orig + 0.591*u ; col 471 <- orig + 1.183*u ; u = unit vector of norm.weight*(E[</think>=248069]-E['   '=262]). 8 of 10 passes used, 2 left unused. Residual failure: answers that close thinking unresolved and loop in the visible answer.\n"); nt.close()
