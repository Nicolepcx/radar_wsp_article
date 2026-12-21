# Notes update only (no edit change while pass 7 runs)
open(os.path.join(WORK,'notes.md'),'a').write("""
## Wait push-pull pair (weights lens over all blocks + TF activations)
- L16 N998: lens z=-15.4 on wait family, act negative at statement ends -> promotes Wait (+2.9 logits at Wait line starts, +1.0 at control line starts).
- L22 N573: lens z=+15.5, act negative exactly before ' Wait' (-4.9 vs -1.3 control) -> suppresses Wait (-5.5 vs -1.4). Brake.
- cos(column, wait-family unembed dir): N998 -0.53, N573 +0.55. No other neuron comes close (next real pushes < 0.5 logit).
## EDIT W1: layers.16.mlp.down_proj[:,998] *= 0 ; layers.22.mlp.down_proj[:,573] *= 2  (rel tensor change 1.6% / 1.5%)
## Pass 6 = forward pass #4 (TF edited W1, same 2 texts)
- P(Wait) at 19 pre-loop wait tokens: 0.354 -> 0.016 (dlogp -3.05, sd .44). Other 3342 pre-loop tokens: mean dlogp +0.0008, sd .05, 0.1% with |d|>0.5.
- replacements: Since/Let/This/Total/Value/So/However/But. gsm 'Wait' loop: cycle-min logprob -0.05..-1.0 -> -1.7..-4.0.
## Pass 7 = forward pass #5: generation edited W1 on D1 (pair with gen_1).
""")
print('ok')
