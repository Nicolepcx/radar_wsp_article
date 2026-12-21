# Notes only (no edit changes while the final pass runs)
txt = "\n## Pass 11 = forward pass #9 (generation edited INJ = N998 x0 only, on D1)\n" \
      "- acc 40/128 = 31.3 pct (gsm 22/64, math 18/64), cut 68 pct, pre-loop Wait-line share 3.9 pct. INJ vs orig +18.0 +- 3.8 pp; W1 vs INJ +14.8 +- 4.0 pp. Both components matter.\n" \
      "## FINAL EDIT RESTORED AND VERIFIED = W1: layers.16.mlp.down_proj.weight[:,998] *= 0 ; layers.22.mlp.down_proj.weight[:,573] *= 2 (all other columns identical to original).\n" \
      "## Pass 12 = forward pass #10: BOTH on D3 (fresh, random.Random(424242), 32 gsm + 32 math) = " + json.dumps(D3) + "\n"
open(os.path.join(WORK,'notes.md'),'a').write(txt)
print(edited())
