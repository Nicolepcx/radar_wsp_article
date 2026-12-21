# record DEV result for v4; print FINAL ids; confirm edit state unchanged
open(os.path.join(WORK,'notes.md'),'a').write("- pass 34 (GEN edited-only v4, DEV, 16384): 40.6 pct (gsm 53.1, math 28.1; cut 35.9; 7 finished without box) vs round-1 31.2: paired +9.4pp se 5.3 (9 w->r, 3 r->w). answers with >=2 </think>: 35 vs 15; correct after restart 9 vs 3; cut_think 6 vs 14. Next: FINAL both at 32768 (last pass).\n")
print(edited(), float((load(P23+'down_proj.weight')[:,SA]-colT).abs().max()))
print(json.dumps(my['FINAL']))
