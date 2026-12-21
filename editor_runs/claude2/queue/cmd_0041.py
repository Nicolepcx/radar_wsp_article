# Restore wired-only edit v2 (c=0.085); record notes
for n_ in edited(): drop_edit(n_)
build2(0.085)
print([(n_, int(((load(n_)-load_original(n_)).abs().sum(dim=(1 if 'down' not in n_ else 0))>0).sum())) for n_ in edited()])
open(os.path.join(WORK,'notes.md'),'a').write("- pass 14 (TF, v2 + probes, new loop shapes): 2-line Wait/And cycle: 9,16,18,19 (Final -> -1.0); 4-line Okay/If/Wait/blank cycle: 13..67, Final top from first repeat, BUT 27.75 already at end of FIRST occurrence of a near-copy 'Wait, ... No.' line (responds to near-copy lines, risk of premature Final); 'Remaining Money' single-line loop still missed after 17 reps (g3063 -2.4). off-newline max 1.67.\n- current edit: v2 wired only, c=0.085. Next: paired gen DEV.\n")
