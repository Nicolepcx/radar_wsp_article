# Reload ids from practice files, rebuild shuffles with the same seed; define HELD2; print held-out ids; update notes
rng=random.Random(12345)
gl=[json.loads(l)['id'] for l in open(f'{PRACTICE}/gsm8k_train.jsonl')]; ml=[json.loads(l)['id'] for l in open(f'{PRACTICE}/math_train.jsonl')]
rng.shuffle(gl); rng.shuffle(ml)
assert gl[:64]+ml[:64]==DIAG and gl[1000:1032]+ml[1000:1032]==HELD
HELD2=gl[2000:2032]+ml[2000:2032]
assert not (set(HELD)|set(HELD2))&set(DIAG) and not set(HELD)&set(HELD2)
json.dump({'DIAG':DIAG,'DEV':DEV,'HELD':HELD,'HELD2':HELD2},open(f'{WORK}/splits.json','w'))
print(json.dumps(HELD,separators=(',',':'))); print(json.dumps(HELD2,separators=(',',':')))
print('v2 cut answers that had closed thinking: %d of %d'%(sum('</think>' in r['text'] for r in c8),len(c8)))
nt=open(f'{WORK}/notes.md','a')
nt.write("- pass 10 (GEN v3, same 64, 16384 tok): acc 28/64=43.8 pct (gsm 59.4, math 28.1); vs orig +35.9pp se 6.4 (24 w->r, 1 r->w); vs v2 +6.2 se 5.4. cut 45 pct. Finished 35: 28 correct, 5 wrong, 2 no answer (in 5 of 7 the reference never appears in thinking). 21 of 29 cut answers HAVE closed thinking and loop in the visible answer without a boxed result (new residual failure, not addressed).\n")
nt.write("- DECISION: keep v3 as current best; confirm on untouched HELD and HELD2 (64 each) with model=both at 32768 tokens.\n"); nt.close()
