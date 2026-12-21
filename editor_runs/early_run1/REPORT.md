# REPORT

**Final model: `original`.** No edit beat the unedited model with thinking off by a margin I can defend.

In short:

- **Stopping can be repaired in layers 10 to 15.** Removing one residual direction from six attention output projections cuts the share of cut-off answers from 37–48% to 12–14% and saves about a third of the tokens. A random-direction control of the same size does neither.
- **Accuracy did not follow.** On held-out problems the best edit gains +1.8 points (SE 2.4). The random control gains +2.2 points (SE 1.7) pooled over both maths sets, so the edits' gains against the stored baseline are not distinguishable from noise in that baseline.
- **Side effects are within error but lean negative.** Against the random control the best edit is at -1.2 points (SE 2.6) on GSM8K, and at -1.0 (SE 1.5) on IFEval against the original.
- **Thinking on is partly repaired, but stays below the bar:** 3.2% to 30.8% at a 4,096-token cap, against 40.5% for the unedited model with thinking off.

## Whether the hypothesis held

| Part of the hypothesis | Verdict | Evidence |
|---|---|---|
| The failure is visible before layer 15 | Yes | A residual direction separates "about to write Wait" from matched line breaks with cross-validated AUC 0.92–0.97 at layer 3, 0.97–0.98 at layer 11, 0.995 at layer 15 |
| It can be changed there, in attention | Yes | Projecting the direction out of the attention outputs of layers 10–15 drops P(Wait) at held-out pre-Wait positions from 0.29 to 0.07; the feed-forward outputs alone give 0.22; random directions give 0.28–0.30 |
| It can be changed strictly before layer 15 | Yes, more weakly | Layers 10–14 only: cut share 36.8% to 19.2% (thinking off), thinking-on accuracy 3.2% to 16.8% at a 4,096 cap |
| It cannot be changed in layers 0–11 alone | Not by this direction | P(Wait) 0.29 to 0.23 at six times the side effect |
| Attribution makes the edit more precise | Partly | It located the writers (attention of layers 12–15, feed-forward of 14–15) and the attention-only edit has the lowest side effect of the full-strength variants; it did not find a single head |
| The edit beats the unedited model with thinking off | **No** | See the scores below |

## What the attempts show

- All 147 cut-off attempts on `math_train` contain "Wait"; 23% of finished attempts do. Cut-off attempts are 0% correct, finished ones 64%.
- The chance of being cut off rises with the number of "Wait"s in the attempt: 0 for none, 0.24 for one, 0.50–0.63 for two, 0.76–0.81 for three, above 0.83 for four or more (train and val).
- Cut-off attempts are mostly lost, not solved-but-unstopped. The reference answer appears somewhere in 31 of 106 (train) and 63 of 157 (val) cut-off attempts, and before the first "Wait" in only 9 and 29.
- Doubt is often productive. On val, 52 of the 73 finished attempts that contain "Wait" are correct.
- Thinking-on answers are the same marker at higher density: about 30 "Wait" per 1,000 tokens.

The contrast I used: the position just before a "Wait" token (457 positions, first three per attempt, `math_train`) against positions with the same preceding token in finished attempts that never say "Wait" (745 positions). This control is easy: log P(Wait) is -1.5 at the first set and -13.3 at the second.

## Attribution

- Direction: `d16` = unit vector of (mean residual before "Wait") minus (mean residual at control positions), at the input of layer 16.
- Which blocks write it (difference in projection, total 1.68): layers 0–11 together 0.36; attention of layers 12, 13, 14, 15: 0.13, 0.21, 0.20, 0.20; feed-forward of 14 and 15: 0.13 and 0.38.
- No single head carries it. The largest head in layer 15 contributes 0.06; layer 11 heads are near zero.
- The gradient of log P(Wait) with respect to the residual agrees with the direction more with depth: cosine 0.14 at layer 8, 0.18 at layer 12, 0.29 at layer 16 (chance is about 0.03).

## Causal tests by forward pass

All on held-out `math_val` attempts (162 pre-Wait positions, 170 control positions), with the weights changed in memory. KL and top-1 agreement are measured at the control positions.

| Change | P(Wait) before "Wait" | KL at controls | Top-1 agreement |
|---|---|---|---|
| None | 0.291 | 0 | 1 |
| `d16`, strength 0.5, layers 10–15 | 0.121 | 0.008 | 0.982 |
| `d16`, strength 1, layers 10–15 | 0.044 | 0.033 | 0.965 |
| `d16`, strength 1, layers 10–15, attention outputs only | 0.073 | 0.014 | 0.988 |
| `d16`, strength 1, layers 10–15, feed-forward outputs only | 0.223 | 0.025 | 0.953 |
| `d16`, strength 1, layers 0–15 | 0.020 | 0.102 | 0.912 |
| `d16`, strength 1.5, layers 0–15 | 0.000 | 5.9 | 0.28 |
| `d15`, strength 1, layers 10–14 | 0.075 | 0.059 | 0.959 |
| `d12`, strength 1, layers 0–11 | 0.234 | 0.207 | 0.853 |
| Random direction, strength 1, layers 0–15 (3 seeds) | 0.280–0.295 | 0.003–0.008 | 0.965–0.988 |

- The dose-response is direction-specific up to strength 1. Above that, any direction breaks the model.
- The doubt does not move to synonyms: the combined probability of Wait, Actually, However, But and Hmm falls with it.
- Earlier "Wait" tokens do not prime later ones. Replacing them with "Now" raises P(Wait) at the second "Wait" from 0.26 to 0.37, so an edit on "attention reads earlier Wait tokens" is ruled out.
- Productive and harmful doubt are not separable on this direction: its projection is 1.51 before a "Wait" in attempts that end cut off, 1.41 in finished-correct ones, 1.59 in finished-wrong ones.

## The edits

None of these is the final model; they are in `models/`.

**Direction removal.** For each listed tensor `W`: `W <- (I - a d d^T) W`, with `d` the unit direction above and `a` the strength.

| Model | Tensors | Direction, strength |
|---|---|---|
| `w16_a10_L10-15_attn` (best) | `layers.{10,12,13,14}.linear_attn.out_proj.weight`, `layers.{11,15}.self_attn.o_proj.weight` | `d16`, 1.0 |
| `w16_a10_L10-15`, `w16_a05_L10-15` | the six above plus `layers.{10..15}.mlp.down_proj.weight` | `d16`, 1.0 and 0.5 |
| `w16_a10_L12-15`, `w16_a10_L0-15` | the same two kinds of tensor in layers 12–15 and 0–15 | `d16`, 1.0 |
| `w15_a10_L10-14_attn` | the attention output projections of layers 10–14 | `d15`, 1.0 |

Each tensor changes by about 3% in relative Frobenius norm.

**Gated brake (`gate_b34`).** One feed-forward neuron in layer 15 (index 1100, the least active one) is rewritten so that it subtracts the doubt direction only deep into a long attempt:

- `gate_proj[1100] = 0.73 * (e - 2.54 * mu/|mu|^2)`
- `up_proj[1100] = mu/|mu|^2`
- `down_proj[:,1100] = -(3.4/norm) * d16`

Here `x` is the normed input of that block, `mu` its mean (so `mu.x/|mu|^2` is about 1 and stands in for a bias), `e` the unit contrast between positions before the fourth-or-later "Wait" and before the first, and `norm` the neuron's mean activation at those deep positions. In forward passes on val it leaves the first "Wait" alone (0.241 to 0.250) and suppresses later ones (0.27–0.34 to 0.03–0.16), with KL 0.008 at control positions.

## Scored comparisons

All thinking off unless stated, four samples on 100 problems (200 prompts for IFEval), paired by problem with the original. Standard errors are in brackets.

| Model | Set | Accuracy % | Paired gain | Cut-off % | Tokens per attempt | Harness gain |
|---|---|---|---|---|---|---|
| `w16_a10_L10-15_attn` | math_train | 40.5 → 45.8 | +5.2 (2.5) | 36.8 → 11.5 | -697 (85) | +6.9 (3.6) |
| `w16_a10_L10-15_attn` | math_val | 36.2 → 38.0 | +1.8 (2.4) | 48.0 → 13.8 | -932 (84) | +0.2 (4.0) |
| `w16_a10_L10-15_attn` | gsm_dev | 59.5 → 55.8 | -3.8 (2.9) | 11.2 → 0.0 | -512 (74) | -8.6 (4.2) |
| `w16_a10_L10-15_attn` | ife_dev | 52.5 → 51.5 | -1.0 (1.5) | 1.2 → 0.5 | -32 (25) | n/a |
| Random control of it | math_train | 40.5 → 43.8 | +3.2 (2.3) | 36.8 → 39.0 | +98 (59) | +4.5 (3.1) |
| Random control of it | math_val | 36.2 → 37.5 | +1.2 (2.6) | 48.0 → 45.2 | -66 (75) | +2.9 (3.6) |
| Random control of it | gsm_dev | 59.5 → 57.0 | -2.5 (2.2) | 11.2 → 8.8 | -38 (63) | -5.0 (3.5) |
| `w16_a10_L10-15` | math_train | 40.5 → 43.5 | +3.0 (2.5) | 36.8 → 12.0 | -711 (88) | +4.1 (3.1) |
| `w16_a10_L10-15` | math_val | 36.2 → 36.0 | -0.2 (2.8) | 48.0 → 13.8 | -870 (85) | -5.3 (4.7) |
| `w16_a05_L10-15` | math_train | 40.5 → 41.8 | +1.2 (2.3) | 36.8 → 23.8 | -370 (68) | +5.3 (3.6) |
| `w16_a05_L10-15` | math_val | 36.2 → 36.8 | +0.5 (2.5) | 48.0 → 29.2 | -425 (73) | -0.4 (3.9) |
| `w16_a10_L12-15` | math_train | 40.5 → 41.2 | +0.8 (2.4) | 36.8 → 13.2 | -712 (86) | +2.8 (3.4) |
| `w16_a10_L0-15` | math_train | 40.5 → 37.8 | -2.8 (2.6) | 36.8 → 3.5 | -1200 (107) | -2.1 (3.4) |
| `w15_a10_L10-14_attn` | math_train | 40.5 → 45.0 | +4.5 (2.5) | 36.8 → 19.2 | -415 (69) | +6.8 (3.5) |
| `gate_b34` | math_train | 40.5 → 43.8 | +3.2 (2.2) | 36.8 → 31.5 | -53 (58) | +4.8 (3.2) |
| `gate_b34` | math_val | 36.2 → 37.5 | +1.2 (2.6) | 48.0 → 45.2 | +4 (61) | -1.6 (3.8) |
| `gate_b34` | gsm_dev | 59.5 → 56.2 | -3.2 (2.1) | 11.2 → 7.2 | -63 (55) | -5.0 (3.7) |
| `gate_b34` | ife_dev | 52.5 → 50.6 | -1.9 (1.4) | 1.2 → 1.0 | -5 (21) | n/a |

Thinking on, capped at 4,096 tokens, `math_train` (the paired gain is against the original with thinking on at the same cap):

| Model | Accuracy % | Paired gain | Cut-off % | Thinking closed % | Tokens per attempt |
|---|---|---|---|---|---|
| Original | 3.2 | | 97.5 | 2.8 | 4047 |
| `w16_a10_L10-15` | 30.8 | +27.5 (3.8) | 68.5 | 40.2 | 3613 |
| `w15_a10_L10-14_attn` | 16.8 | +13.5 (2.5) | 84.0 | 21.5 | 3918 |

### Why I do not count the accuracy gains

- **Every edit and the random control gain 1 to 5 points on `math_train`.** They all share one stored run of the original (40.5%), so an unlucky baseline draw shows up as a gain for anything compared with it. The same pattern, reversed, appears on `gsm_dev`.
- **Edit minus control, paired by problem**, removes that shared offset:

| Model | Maths, pooled (n=200) | Maths with harness | GSM8K | GSM8K with harness |
|---|---|---|---|---|
| `w16_a10_L10-15_attn` | +1.2 (1.8) | -0.1 (2.8) | -1.2 (2.6) | -3.6 (3.6) |
| `gate_b34` | +0.0 (1.4) | -2.1 (2.3) | -0.8 (2.3) | +0.0 (3.4) |

- **The behaviour is specific; the accuracy is not.** Against the control the attention edit saves 830 tokens per attempt (SE 63) and removes about 30 points of cut-off share. Its accuracy difference is within one standard error of zero.
- **`w16_a10_L10-15_attn` was the best of five variants on train**, so its train figure is also selection-biased. Its unbiased figure is val: +1.8 (SE 2.4).

### Why accuracy does not move

- The attempts that used to be cut off now finish, but are right only about a quarter of the time; most were lost rather than unstopped.
- The edit also removes self-correction. Example: for C(31,28) the edited model gets 4495, cross-checks to 1435, writes "both methods yield the same result" and boxes 1435.
- The gated brake keeps self-correction (accuracy of finished attempts 0.64 and 0.69, unchanged), but late spirals then turn into verbatim loops (31 and 46 of 400 attempts, against 4 and 3) instead of conclusions, so neither tokens nor accuracy improve.

## Not tested

- Thinking on at the full 32,768 tokens, and thinking on for `w16_a10_L10-15_attn` itself (its sibling with the feed-forward tensors was scored instead).
- A random control for the gated brake, and a control on `ife_dev`.
- The gated brake at other strengths or thresholds, or combined with the direction removal.
- Individual feed-forward neurons or key/query edits; only output projections were edited.
- A second sampling run of the original. The tool caches one, which is why the random control had to stand in for baseline noise.
- A better-matched control set for the direction; the one used is easy to separate.

## Housekeeping

- 20 scoring calls on edited models were used. The tool's counter shows fewer because my queued calls raced on its log file.
- If you want the stop repair and token saving regardless of accuracy, the model to score is `w16_a10_L10-15_attn`; expect the same accuracy as the original within error.
- Scripts are in `work/`: `mk.py` and `mkgate.py` build the edits, `causal1.py`, `causal2.py` and `causal4.py` are the forward-pass tests, `attr1.py` and `attr2.py` the attribution, `table.py` the score table.
