# Diagnosis 2 (rerun): what do cut answers look like? Hypothesis: reasoning reaches the answer early, then loops/drifts without </think>
cut_idx = [i for i,r in enumerate(G1) if r['cut'] in (True,'True')]
print(len(cut_idx))
for i in cut_idx[:2] + [j for j in cut_idx if G1[j]['source']=='math'][:1]:
    show(i, 420)
