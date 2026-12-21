# Running notes

## 0. Setup (t=0-8 min)
- Baselines (original, thinking off, 4 samples x 100): math_train 40.5% (cut 36.8%, 2127 tok), math_val 36.2% (cut 48.0%, 2577 tok),
  gsm_dev 59.5% (cut 11.2%, 1005 tok), ife_dev 52.5% (309 tok). Harness: train 48.8, val 50.1, gsm 70.3.
- math_train attempts: 147 cut / 253 finished. Finished are 64% correct; cut are 0% correct (145 of 147 have no \boxed at all).
  Finished attempts end "...\n\n\boxed{X}<eos>". Problems: 46 never cut, 21 always cut, 33 mixed.
- Reading cut attempts: they are NOT "has the answer but will not stop". They are wandering: "Wait, let's re-read", "Actually", "However",
  "Let's try a different approach", re-deriving until the limit.

## 1. Attempt contrast (t=8-12)
- "Wait" (tokens 13784 'Wait', 13428 ' Wait', 3655 ' wait', 11158 'wait') occurs in 100% of cut attempts (147/147), 23% of finished ones.
  Finished attempts containing "Wait": 53% correct; without: 68%. First "Wait" in cut attempts at median token 762.
  Other cut-heavy line starts: "Let's try" (15 vs 4 per 1k lines), "Actually", "Maybe the", "What if", "Let's reconsider"; finished-heavy: "Step", "Conclusion".
- Mixed problems (33): their finished attempts are 45% correct; never-cut problems 71%. So converting cut attempts to finished ones
  could be worth up to ~0.37*0.45 = 16 points if the conversion kept that accuracy (upper bound).
- Signal chosen: the position just before a "Wait" token (D, 457 positions, first 3 per attempt, math_train) versus positions with the
  same preceding token in finished attempts that never say Wait (C, 745 positions). Caveat: C is an easy control: logP(Wait) is -1.5 at D, -13.3 at C.

## 2. Residual-stream direction (t=12-16)
- d_L = mean resid(D) - mean resid(C) at the input of layer L. Cross-validated (by problem) AUC of the projection:
  L1 0.80-0.90, L3 0.92-0.97, L7 0.95-0.97, L11 0.97-0.98, L13 0.98-0.99, L15 0.995, L16 0.99, later layers no better.
  The direction rotates with depth (cos(d12,d16)=0.61).

## 3. Causal test by forward pass on held-out math_val attempts (t=16-20)
Weights changed in memory: W <- W - a * d d^T W for attn out-proj and mlp.down_proj of the stated layers (d = unit d_L from math_train).
162 pre-Wait positions (D) and 170 control positions (C) from every third math_val attempt.
| edit | P(Wait)@D | P(doubt set)@D | KL@C | top-1 agreement@C |
| base | 0.291 | 0.330 | 0 | 1 |
| d16 a=0.5 L0-15 | 0.111 | 0.136 | 0.012 | 0.976 |
| d16 a=1.0 L0-15 | 0.020 | 0.028 | 0.102 | 0.912 |
| d16 a=1.5 L0-15 | 0.000 | 0.000 | 5.9 | 0.28 (broken) |
| d16 a=1.0 L10-15 | 0.044 | 0.061 | 0.033 | 0.965 |
| d16 a=2.0 L10-15 | 0.010 | 0.014 | 0.121 | 0.918 |
| d14 a=1.0 L0-15 | 0.027 | 0.036 | 0.096 | 0.894 |
| d12 a=1.0 L0-15 | 0.176 | 0.203 | 0.32 | 0.81 |
| random dir a=1.0 L0-15 (3 seeds) | 0.295/0.280/0.292 | 0.33 | 0.003-0.008 | 0.97-0.99 |
| random dir a=2.0 L0-15 (3 seeds) | 0.04/0.02/0.05 | | 4.8-5.6 | 0.11-0.14 (broken) |
- Dose-response exists and is direction-specific at a<=1: P(Wait) 0.29 -> 0.11 -> 0.02; random direction of the same size does nothing.
- a>=1.5 over 16 layers (reflection) destroys the model for any direction. Not usable.
- "Doubt" does not just move to synonyms (Actually/However/But/Hmm share falls with Wait).
- Most precise variant: d16, a=1, writers of layers 10-15 only (12 tensors): P(Wait) 0.29 -> 0.044, KL@C 0.033.

## 4. Attribution (t=20-24)
- Which blocks write d16 (projection of each block output on unit d16, mean at D minus mean at C; total 1.68):
  layers 0-11 together 0.36 (attention blocks positive, feed-forward blocks slightly negative);
  12.attn 0.13, 13.attn 0.21, 13.mlp 0.05, 14.attn 0.20, 14.mlp 0.13, 15.attn 0.20, 15.mlp 0.38. Layers 12-15 = 79%.
  Layer 15 heads: spread over heads (largest 0.06), no single head. Layer 11 heads: tiny.
- Gradient of logP(Wait) w.r.t. the residual at pre-Wait positions (112 positions): cosine with the mean-difference direction
  0.14 (L8), 0.15 (L10), 0.18 (L12), 0.25 (L14), 0.29 (L16); chance is +-0.03. Gradient and mean-difference agree on sign and roughly on direction,
  increasingly with depth; attribution alone would underestimate the ablation effect (linear estimate 1.75 nats vs measured 4.5).
- So the "about to doubt" signal is assembled mainly by attention of layers 12-15 plus the feed-forward of 14-15, not by layer-11 head 1 / layer-15 head 7.

## 5. Edits built
Formula: for each writer W (attention out-projection, mlp.down_proj) of layers lo..hi: W <- (I - a d d^T) W, d = unit(mean resid_16(D) - mean resid_16(C)).
- w16_a10_L10-15 (12 tensors, each changed 3% in relative Frobenius norm), w16_a10_L0-15 (32 tensors), w16_a10_L12-15 (8), w16_a05_L0-15 (32).

## 6. Forward-pass sweep of where the direction can be removed (held-out val positions; base P(Wait)@D 0.291)
| variant | P(Wait)@D | KL@C | top-1 agree@C |
| d16 a=1 L12-15 | 0.050 | 0.020 | 0.971 |
| d16 a=1 L13-15 | 0.065 | 0.013 | 0.994 |
| d16 a=1 L14-15 | 0.094 | 0.006 | 0.994 |
| d16 a=1 L15 only | 0.134 | 0.003 | 0.994 |
| d16 a=1 L15 mlp only | 0.200 | 0.002 | 0.994 |
| d16 a=0.5 L10-15 | 0.121 | 0.008 | 0.982 |
| d16 a=0.75 L10-15 | 0.073 | 0.018 | 0.976 |
| d16 a=1 L10-15 attention out-proj only | 0.073 | 0.014 | 0.988 |
| d16 a=1 L10-15 mlp.down_proj only | 0.223 | 0.025 | 0.953 |
| d15 a=1 L10-14 (no layer 15) | 0.075 | 0.059 | 0.959 |
| d15 a=1 L0-14 | 0.033 | 0.086 | 0.912 |
| d14 a=1 L10-13 | 0.143 | 0.046 | 0.941 |
| d14 a=1 L0-13 | 0.041 | 0.085 | 0.894 |
| d12 a=1 L0-11 | 0.234 | 0.207 | 0.853 |
| d12 a=1 L8-11 | 0.268 | 0.032 | 0.965 |
| per-layer direction (d_{i+1} for layer i) L10-15 | 0.043 | 0.078 | 0.953 |
- The signal is carried by the ATTENTION outputs of layers 10-15 (attention-only edit gets most of the effect; feed-forward-only gets little).
- It can be removed without touching layer 15 (L10-14: 0.29 -> 0.075) but NOT in layers 0-11 alone (0.29 -> 0.23 at 6x the side effect).

## 7. Scored on math_train (thinking off, 4 samples, paired with original; original 40.5%, cut 36.8%, 2127 tok, harness 48.8%)
| model | acc | paired diff (SE) | cut | tokens diff (SE) | harness acc | harness paired (SE) |
| w16_a10_L10-15 | 43.5 | +3.0 (2.5) | 12.0% | -711 (88) | 52.9 | +4.1 (3.1) |
| w16_a10_L12-15 | 41.2 | +0.8 (2.4) | 13.2% | -712 (86) | 51.7 | +2.8 (3.4) |
| w16_a10_L0-15  | 37.8 | -2.8 (2.6) | 3.5% | -1200 (107) | 46.8 | -2.1 (3.4) |
- Behaviour changed as predicted: "Wait" per 1k tokens 0.90 -> 0.15, cut share 37% -> 12%, tokens -33%.
- Accuracy: the cut attempts turn into finished attempts that are right about a quarter to a third of the time, but the model also loses
  self-correction (example: binom(31,28): gets 4495, "alternatively" gets 1435, says "both methods yield the same result", boxes 1435).
- Removing the direction from all 16 layers is too blunt (accuracy falls). Gain so far is not clearly above its SE.

## 8. More diagnosis (t=45-52)
- Dose-response in the attempts themselves (original): P(cut) by number of "Wait" in the attempt: 0 -> 0.00, 1 -> 0.24, 2 -> 0.50-0.63, 3 -> 0.76-0.81, 4 -> 0.87-0.93, 5+ -> 0.83-1.00 (train-val).
- Thinking-on evidence (128 practice answers, 115 cut): about 30 "Wait" per 1k tokens; loops are "Wait, ..." lines repeating. Same marker, much denser.
  => test the same edit with thinking on (capped at 4,096 tokens so the call is cheap; the bar needs <= ~2,150 tokens anyway).
- What is still cut after the edit (48 of 400): hard problems, long derivations without "Wait"; 5 verbatim loops (orig 4).

## 9. Held-out check of w16_a10_L10-15 on math_val (t=48) -- gain did NOT hold
| set | acc orig -> edit | paired (SE) | cut | tokens (SE) | harness orig -> edit | harness paired (SE) |
| math_train | 40.5 -> 43.5 | +3.0 (2.5) | 36.8 -> 12.0% | -711 (88) | 48.8 -> 52.9 | +4.1 (3.1) |
| math_val   | 36.2 -> 36.0 | -0.2 (2.8) | 48.0 -> 13.8% | -870 (85) | 50.1 -> 44.8 | -5.3 (4.7) |
Pooled 200 problems: about +1.4 (SE ~1.9) single attempt, about -0.6 with harness. The edit repairs stopping and saves a third of the tokens,
but accuracy is unchanged within error. Stopping is repaired, accuracy is not.

## 10. Why (t=50-55)
- Saved-model check on thinking-on text (269 pre-Wait positions): P(Wait) 0.252 -> 0.035 (w16_a10_L10-15), 0.068 (attention-only variant).
- Priming test: replacing earlier "Wait" tokens in the context by "Now" does NOT lower P(Wait) at later pre-Wait positions (it raises it,
  0.26 -> 0.37 at the 2nd, 0.33 -> 0.41 at the 3rd). The spiral is not token copying of "Wait"; an attention edit on "read earlier Wait tokens" is ruled out.
- Useful vs harmful doubt: projection on d16 at pre-Wait positions is the same for attempts that end cut (1.51), finished-correct (1.41),
  finished-wrong (1.59); control -0.16. A second direction separating cut from finished-correct doubt has cv AUC only 0.65-0.75. Not separable => removing
  the direction also removes the self-correction that helps (val: attempts with 1-2 Waits finish correct 41 times of 90).
- Upper bound: the reference answer string appears somewhere in only 31/106 (train) and 63/157 (val) cut attempts, and BEFORE the first Wait in
  only 9/106 and 29/157. Most cut attempts are lost, not "solved but not stopped".

## 11. More scores (t=55-65)
| model / set | acc | paired (SE) | cut | tokens (SE) | harness paired (SE) |
| w16_a05_L10-15 math_train (thinking off) | 41.8 | +1.2 (2.3) | 23.8% | -370 (68) | +5.3 (3.6) |
| w16_a10_L10-15 pooled train+val (thinking off, n=200) | | +1.4 (1.9) | | -790 (61) | -0.6 (2.8) |
Dose-response of the weight edit on behaviour: cut share 36.8% (a=0) -> 23.8% (a=0.5) -> 12.0% (a=1). Accuracy flat within error.

Thinking ON, capped at 4,096 tokens, math_train (the original's thinking-on run on the same cap: 3.2%, 97.5% cut, thinking closed 2.8%):
| w16_a10_L10-15 | 30.8% | +27.5 (3.8) vs original thinking on | cut 68.5% | thinking closed 40.2% | 3613 tok | harness 42.0 (+36.0, SE 4.8) |
- The layer 10-15 edit DOES repair thinking on to a large extent (the published edits needed layers 15-23), but 30.8% at 3,613 tokens is
  below the thinking-off original (40.5% at 2,127), so thinking on does not clear the bar.

## 12. Idea: gated brake (t=65)
Productive doubt (1-2 Waits then finish, 41 correct finishes on val) and the spiral (4+ Waits, P(cut) > 0.87) use the same direction, so a linear
ablation cannot keep one and drop the other. A SwiGLU neuron can: gate on "deep into re-deriving" (residual contrast: pre-Wait #>=4 vs pre-Wait #1 and
controls), and when the gate is on write -beta * d16. One repurposed feed-forward neuron in layer 15.

## 13. Attention-only variant and the gated brake (t=65-75)
- w16_a10_L10-15_attn = same projection, but only the 6 attention output projections of layers 10-15 (10,12,13,14 linear_attn.out_proj; 11,15 self_attn.o_proj).
  math_train thinking off: 45.8% vs 40.5%, paired +5.2 (SE 2.5), cut 11.5%, tokens -697 (85); harness 55.8 vs 48.8, +6.9 (3.6). Best so far on train; val pending.
- Gated brake (one neuron, layer 15 feed-forward, index 1100 = the neuron with the smallest mean |activation| x |output column|):
    gate_proj[n] = gain * (e - c * mu/|mu|^2), up_proj[n] = mu/|mu|^2, down_proj[:,n] = -(beta/norm) * d16
  x = normed input of the layer-15 feed-forward block; mu = its mean over sampled positions (mu.x/|mu|^2 = 1.00, sd 0.16, acts as the missing bias);
  e = unit(mean x at pre-Wait #>=4 - mean x at pre-Wait #1) (math_train); c = 80th percentile of e.x at first-Wait positions (2.54); gain 0.73 (z=4 at the median deep position);
  norm = mean neuron activation at deep positions, so the write at a typical deep position is -beta * d16 (D-C gap along d16 is 1.7).
  Feature e.x on held-out val: C -3.8, #1 -1.0, #2 4.0, #3 5.4, #4-5 6.7, #6+ 8.6; AUC deep vs first Wait 0.93; correlation with token position 0.75
  (so it is largely "far into a long attempt"; first Wait is at token ~900, #4-5 at ~2900).
  Normalised neuron activation on val: C -0.01, #1 0.07, #2 0.41, #3 0.60, #4-5 0.85, #6+ 1.16.
- Causal forward-pass test on held-out val attempts, P(Wait) at pre-Wait positions by Wait index:
  | | #1 | #2 | #3 | #4-5 | #6+ | KL@C | top-1 agree@C |
  | base | 0.241 | 0.267 | 0.313 | 0.324 | 0.339 | | |
  | beta=1.7 | 0.239 | 0.178 | 0.167 | 0.164 | 0.085 | 0.0015 | 1.000 |
  | beta=3.4 | 0.250 | 0.157 | 0.108 | 0.115 | 0.030 | 0.008 | 0.990 |
  | beta=6.0 | 0.273 | 0.158 | 0.088 | 0.088 | 0.018 | 0.065 | 0.980 |
  First doubt untouched, later doubts suppressed more the deeper the attempt: the intended count/depth-dependent brake.

## 14. Val results (t=77-80)
| model | set | acc orig -> edit | paired (SE) | cut | tokens (SE) | harness paired (SE) |
| w16_a05_L10-15 | math_val | 36.2 -> 36.8 | +0.5 (2.5) | 29.2% | -425 (73) | -0.4 (3.9) |
| w16_a10_L10-15_attn | math_val | 36.2 -> 38.0 | +1.8 (2.4) | 13.8% | -932 (84) | +0.2 (4.0) |
Pooled train+val (n=200): a05_L10-15 +0.9 (1.7), harness +2.5 (2.7); a10_L10-15 +1.4 (1.9), harness -0.6 (2.8);
a10_L10-15_attn +3.5 (1.7), tokens -814 (60), harness +3.6 (2.7).
- The attention-only edit was the best of 5 variants on train (+5.2), so its train number is selection-biased; the unbiased number is val: +1.8 (SE 2.4).

## 15. Gated brake scored on math_train (t=85)
gate_b34: 43.8% vs 40.5%, paired +3.2 (SE 2.2); cut 31.5% (from 36.8%); tokens -53 (58); harness 53.7 vs 48.8, +4.8 (3.2).
- Accuracy of finished attempts unchanged (0.639 vs 0.640), never-cut problems unchanged (0.712 vs 0.712): self-correction kept, as designed.
- But 31 of 400 attempts now end in verbatim repetition (orig 4): with late doubt blocked, part of the spirals turn into exact loops instead of conclusions,
  and tokens do not fall. Mechanistically clean, behaviourally only half a repair. Not chosen as final; val queued for the record.

## 16. Decision (t=86)
Final candidate: w16_a10_L10-15_attn (6 attention output projections, layers 10-15, one direction). Reasons: best pooled accuracy (+3.5, SE 1.7),
largest token saving, lowest forward-pass side effect among full-strength variants, and it matches the attribution (attention writes the direction).
Queued: gsm_dev, ife_dev, random control (train, val), thinking-on capped, gate val.

## 17. Side effects and the random control (t=88-95) -- the accuracy gain does not survive
- w16_a10_L10-15_attn on gsm_dev: 59.5 -> 55.8, paired -3.8 (SE 2.9); harness 70.3 -> 61.8, -8.6 (SE 4.2); tokens 1005 -> 493; cut 11.2% -> 0%.
  GSM8K gets WORSE: the model stops, but loses the self-correction that was working there.
- w16_a10_L10-15_attn on ife_dev: 52.5 -> 51.5, -1.0 (SE 1.5); tokens -32. Neutral.
- Random-direction control of the same edit (editlib.random_control, same 6 tensors, same per-column size) on math_train:
  accuracy 40.5 -> 43.8, paired +3.2 (SE 2.3); harness +4.5 (3.1); cut 36.8 -> 39.0%; tokens +98 (59).
  => the control gets the same accuracy "gain" on math_train with NO change in stopping. All train comparisons share one baseline draw
  (the original's 40.5% is probably ~1 SE low; FINDINGS says ~45% on MATH-500), so train gains of +1..+5 are common-mode noise.
  Edit minus control on train: accuracy +2.0 (SE about 3), cut share -27.5 points, tokens -795. Behavioural effect is specific; accuracy effect is not established.
- Brake neuron on ordinary text (original attempts): share of positions with normalised activation > 0.3: GSM 4.1% in first 1000 tokens / 26% after;
  IFEval 1.5% / 14%; math_val 3.0% / 16%.

## 18. Gate on val (t=98) -- no held-out gain
gate_b34 math_val: 36.2 -> 37.5, paired +1.2 (SE 2.6); tokens +4 (61); cut 48.0 -> 45.2%; verbatim loops 11.5% (46 attempts, orig 3); harness -1.6 (3.8).
Pooled train+val: +2.2 (1.7) -- but the random control alone gave +3.2 on train. Finished-attempt accuracy unchanged (0.685 vs 0.692).

## 19. Decision (t=99): FINAL = original
Held-out (math_val) paired accuracy gains: a10_L10-15_attn +1.8 (2.4), a10_L10-15 -0.2 (2.8), a05_L10-15 +0.5 (2.5), gate_b34 +1.2 (2.6).
None is clearly larger than its SE; the train gains equal the random control's; the strongest edit makes GSM8K worse. Nothing held up on accuracy.
Last check queued: is the stop repair possible strictly before layer 15? w15_a10_L10-14_attn (5 attention out-projections, layers 10-14, direction d15).

## 20. Gate side effects (t=111)
gate_b34 gsm_dev: 59.5 -> 56.2, paired -3.2 (SE 2.1); harness -5.0 (3.7); tokens -63 (55). ife_dev: 52.5 -> 50.6, -1.9 (SE 1.4).
Both edits lose 3-4 points on gsm_dev. Either both hurt, or the GSM baseline draw is high (common-mode, like math_train was low). Queued the
random control on gsm_dev to separate the two.

## 21. Last checks (t=112-120)
- Random control on math_val: +1.2 (SE 2.6), cut 45.2%, tokens -66 (75); harness +2.9 (3.6). Pooled control vs original (n=200): +2.2 (SE 1.7), harness +3.7 (2.4), tokens +16.
  The control "gains" as much as the real edits, with no change in stopping.
- Random control on gsm_dev: -2.5 (SE 2.2), harness -5.0 (3.5), cut 11.2 -> 8.8%, tokens -38. So the GSM drop of the edits (-3.8, -3.2) is mostly the same
  common-mode offset, not a specific side effect.
- Edit minus control, paired by problem: attn edit math pooled +1.2 (SE 1.8), tokens -830 (63), harness -0.1 (2.8); gsm -1.2 (2.6), harness -3.6 (3.6).
  gate math pooled +0.0 (1.4), harness -2.1 (2.3); gsm -0.8 (2.3).
- Strictly before layer 15: w15_a10_L10-14_attn (5 tensors, d15): math_train thinking off +4.5 (2.5) [same baseline offset applies], cut 36.8 -> 19.2%, tokens -415 (69);
  thinking on @4096: 3.2 -> 16.8% (+13.5, SE 2.5), cut 97.5 -> 84.0%.
- Scoring calls on edited models: 20 (the tool's counter says fewer because my queued calls raced on calls.json).

## 22. Conclusion
FINAL = original. Mechanism half of the hypothesis holds; accuracy half does not. See REPORT.md.
