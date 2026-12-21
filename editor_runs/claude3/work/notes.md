# notes (editor claude3)

- run 4: selected D1 = 64 GSM8K + 64 MATH (random.Random(1234).sample), for diagnostic generation pass 1 (original, n=1, max_tokens 32768, activations all layers + mlp).

## Pass 1 (generation, original, D1=64 gsm8k+64 math, n=1, 32768 tok) -- job failed with CUDA OOM in activation capture (free), but gen_1.jsonl was written
- acc gsm8k 8/64=12.5%, math 9/64=14.1%. 111/128 flagged cut_at_max_tokens (112 by the cut field); none of the cut ones contains </think>.
- all 17 finished answers are correct (median tokens gsm8k 9234, math 4435).
- 109/112 cut answers end in an exact periodic token loop (>=97% match); 3 are 'counting' loops. period median 46 tok (IQR 26-120); onset median 5025 tok (p10 1911, p90 10848).
- => dominant failure = verbatim self-copy loop inside thinking, never emits </think>.

- forward tool: 'texts_file' not supported (failed pass 2, free) -> TF texts must be typed inline; plan: 2 short loop texts with attn+hidden+mlp_act.

- CORRECTION: first onset estimate was biased early (<=~1000 tok). Strict onset pctiles (p0,10,25,50,75,90,100): [1180.0, 2854.2000000000003, 4217.0, 6453.0, 8408.0, 12075.200000000003, 32724.0]

## Pass 3 = forward pass #1 (TF original, 2 loop texts: math_train_algebra_620 [p=32,s=1612,K=10], gsm8k_train_6929 [p=22,s=1751,K=9]); dir WORK/fwd_3
- loop-token mean prob by cycle: algebra .926,.960,.948,...,.972 ; gsm .924,.934,.967,.979,.986,.991,.993,.995,.996. weakest in-cycle position p: gsm .37->.866->.995->.999.
- induction-target attention in loop (text0/text1): L15H7 .67/.73, L23H5 .53/.61, L11H1 .65/.33, L19H5 .44/.36, L23H7 .33/.32, L23H0 .25/.37, L23H4 .26/.32; ~0 pre-loop.
- repetition direction (late cycles - cycle 0, matched tokens): |d|/|h| ~0.25-0.35 in layers 10-22, cos between texts .76 (L2) -> ~.3 (L10-22).
- repetition neurons (consistent both texts, eff=delta/sd): L11N1700 +.18/+.19 (eff 5.4), L12N1226 +.27/+.59, L10N2480 -, L9N42 +, L12N161 -, L10N825 +, L11N498 +, L14N639 +; concentrated in blocks 7-15.
- EDIT TEST H7 (necessity): zero o_proj cols of heads (15,7),(23,5),(11,1),(19,5),(23,7),(23,0),(23,4) -> TF edited pass on same 2 texts.

## Pass 4 = forward pass #2 (TF edited, H7 heads zeroed, same 2 texts)
- in-loop mean logprob/token: algebra -.04..-.06 -> -.22..-.34 ; gsm -.004..-.09 -> -.18..-.29 ; cycle-min logprob ~ -1.2..-1.5 (base -.05..-.6); top1==loop token only 91% of positions (base 100%).
- collateral: pre-loop mean logprob algebra -.335 -> -.403, gsm -.526 -> -.680.
- => induction heads are necessary for loop lock-in (causal). Pass 5 = forward pass #3: generation edited (H7x0) on D1, to pair with gen_1.

## Pass 5 = forward pass #3 (generation edited H7x0 on D1, paired with gen_1 by fixed seeds)
- acc 17/128 = 13.3% vs original 17/128; gsm 12/64 vs 8/64 (diff +6.2 +- 6.2 pp), math 5/64 vs 9/64 (-6.2 +- 4.9 pp); wrong->right 13, right->wrong 13 (13 of the 17 originally correct were lost).
- cut share 70% (orig 87%); only 34/90 cut are exact periodic loops (onset median 30k); 21 finished wrong; finished median 14k tokens.
- => H7 ablation breaks exact loops but not the dithering, and damages competence. EDIT DROPPED.

## Doubt-marker analysis (original gen_1 + TF pass 3)
- finished answers end thinking with a commit line ('Ready to generate response.', 'Final check complete.', 'Done.') then </think>.
- 'Wait' is the top line opener; share of lines by quarter of pre-loop text: math cut 9/17/23/37%, gsm cut 5/9/13/20%; finished math 2->7%. 82% (gsm) / 92% (math) of loop units contain 'Wait'.
- NOTE hidden_24 from the tool is POST final norm (norm ~131).
- L16 N998: down_proj column suppresses exactly the wait-token family; activation strongly negative (to -6) at ends of statements/questions => pushes 'Wait'. Direct Wait-specific push ~+1.7 logits at Wait line starts (largest single neuron). Others: L20 N1111 (Oh/Ah/Well), L18 N1261 (Let).

## Wait push-pull pair (weights lens over all blocks + TF activations)
- L16 N998: lens z=-15.4 on wait family, act negative at statement ends -> promotes Wait (+2.9 logits at Wait line starts, +1.0 at control line starts).
- L22 N573: lens z=+15.5, act negative exactly before ' Wait' (-4.9 vs -1.3 control) -> suppresses Wait (-5.5 vs -1.4). Brake.
- cos(column, wait-family unembed dir): N998 -0.53, N573 +0.55. No other neuron comes close (next real pushes < 0.5 logit).
## EDIT W1: layers.16.mlp.down_proj[:,998] *= 0 ; layers.22.mlp.down_proj[:,573] *= 2  (rel tensor change 1.6% / 1.5%)
## Pass 6 = forward pass #4 (TF edited W1, same 2 texts)
- P(Wait) at 19 pre-loop wait tokens: 0.354 -> 0.016 (dlogp -3.05, sd .44). Other 3342 pre-loop tokens: mean dlogp +0.0008, sd .05, 0.1% with |d|>0.5.
- replacements: Since/Let/This/Total/Value/So/However/But. gsm 'Wait' loop: cycle-min logprob -0.05..-1.0 -> -1.7..-4.0.
## Pass 7 = forward pass #5: generation edited W1 on D1 (pair with gen_1).

## Pass 7 = forward pass #5 RESULT (generation edited W1 on D1, paired with gen_1 by fixed seeds)
- acc 59/128 = 46.1% vs 17/128 = 13.3%; paired diff +32.8 +- 4.6 pp (gsm +39.1 +- 6.5, math +26.6 +- 6.4); wrong->right 45, right->wrong 3.
- cut share 51.6% (orig 87%); wrong answers 5.  CURRENT BEST EDIT = W1.

- W1 on D1: Wait-opening lines 41% -> 0.2%; finished 62 (92% correct); 66 cut, 60 periodic loops (If/Let's/So/Maybe/But); only 3 commit-type loops.
- D2 (confirmation, random.Random(98765), 32 gsm + 32 math, disjoint from D1): ["gsm8k_train_1089", "gsm8k_train_6425", "gsm8k_train_4879", "gsm8k_train_4636", "gsm8k_train_5862", "gsm8k_train_778", "gsm8k_train_6154", "gsm8k_train_3515", "gsm8k_train_3980", "gsm8k_train_2159", "gsm8k_train_3594", "gsm8k_train_5605", "gsm8k_train_5358", "gsm8k_train_189", "gsm8k_train_6965", "gsm8k_train_3377", "gsm8k_train_7234", "gsm8k_train_395", "gsm8k_train_2549", "gsm8k_train_6147", "gsm8k_train_6632", "gsm8k_train_2177", "gsm8k_train_6503", "gsm8k_train_7274", "gsm8k_train_4592", "gsm8k_train_6129", "gsm8k_train_813", "gsm8k_train_6433", "gsm8k_train_1954", "gsm8k_train_1590", "gsm8k_train_1600", "gsm8k_train_6153", "math_train_prealgebra_806", "math_train_intermediate_algebra_1135", "math_train_algebra_1603", "math_train_counting_and_probability_398", "math_train_intermediate_algebra_1205", "math_train_number_theory_842", "math_train_algebra_135", "math_train_number_theory_427", "math_train_precalculus_713", "math_train_intermediate_algebra_287", "math_train_intermediate_algebra_804", "math_train_algebra_404", "math_train_geometry_345", "math_train_algebra_591", "math_train_number_theory_507", "math_train_algebra_342", "math_train_geometry_611", "math_train_algebra_334", "math_train_counting_and_probability_622", "math_train_intermediate_algebra_55", "math_train_precalculus_77", "math_train_algebra_1610", "math_train_number_theory_723", "math_train_counting_and_probability_209", "math_train_precalculus_577", "math_train_counting_and_probability_450", "math_train_intermediate_algebra_731", "math_train_prealgebra_550", "math_train_counting_and_probability_516", "math_train_intermediate_algebra_184", "math_train_algebra_1336", "math_train_prealgebra_804"]

## Pass 8 = forward pass #6 (generation BOTH on D2, unseen; W1)
- original 3/64 = 4.7% (gsm 2/32, math 1/32; cut 97%) ; edited 26/64 = 40.6% (gsm 19/32 = 59.4%, math 7/32 = 21.9%; cut 53%, wrong 4).
- paired diff +35.9 +- 6.4 pp, wrong->right 24, right->wrong 1.  W1 CONFIRMED on unseen problems.
- attention check: induction-head total mass on earlier copies rises with cycle number (L15H7 .25->.81) while most-recent-copy mass is flat => lock-in feedback is internal to attention; no lock-in edit pursued.

- commit-line scan of W1 outputs (D1+D2): 84% of finished answers have commit lines (median 2 failed attempts before close); only 15/100 cut answers have any commit line => 'close after commit' could rescue only a few %; not pursued.
- 'Let's' follow-ups similar in cut vs finished => 'let' neuron (L18 N1261) not a doubt unit; not pursued.
## Dose-response: W0.5 = N998 x0.5, N573 x1.5 -> generation edited on D1 (forward pass #7)

## Pass 9 = forward pass #7 (generation edited W0.5 on D1)
- acc 58/128 = 45.3% (gsm 26/64 = 40.6%, math 32/64 = 50.0%), cut 53%, wrong 3.  vs W1 59/128 (gsm 33, math 26): same overall => accuracy saturates by half strength.
- pooled D1+D2 for W1: orig 10.4% -> 44.3%, diff +33.9 +- 3.7 pp (n=192). By MATH level W1: L1-2 62%, L3 35%, L4 47%, L5 16%.
- W0.5 vs orig: +32.0 +- 4.3 pp (wrong->right 42, right->wrong 1). W0.5 vs W1: -0.8 +- 4.4 (gsm -10.9 +- 5.9, math +9.4 +- 6.2; agreement 76%, solved under either 74/128).
- pre-loop Wait-opening line share: orig 14.8% | W0.5 0.90% | W1 0.31%.
## Dose-response: W0.25 = N998 x0.75, N573 x1.25 -> generation edited on D1 (forward pass #8)

## Pass 10 = forward pass #8 (generation edited W0.25 on D1)
- acc 49/128 = 38.3% (gsm 24/64, math 25/64), cut 60.9%.
- DOSE-RESPONSE on D1 (strength: acc, cut share): 0: 13.3%, 87% | 0.25: 38.3%, 61% | 0.5: 45.3%, 53% | 1.0: 46.1%, 52%.
- dose table (strength: acc, cut, pre-loop Wait-line share): 0: 13.3%, 87.5%, 14.8% | 0.25: 38.3%, 60.9%, 2.6% | 0.5: 45.3%, 53.1%, 0.9% | 1: 46.1%, 51.6%, 0.31%. W0.25 vs orig +25.0 +- 4.2; W1 vs W0.25 +7.8 +- 3.9.
## Component test: INJ = N998 x0 only -> generation edited on D1 (forward pass #9). REMEMBER: final edit to restore = W1 (N998 x0, N573 x2).

## Pass 11 = forward pass #9 (generation edited INJ = N998 x0 only, on D1)
- acc 40/128 = 31.3 pct (gsm 22/64, math 18/64), cut 68 pct, pre-loop Wait-line share 3.9 pct. INJ vs orig +18.0 +- 3.8 pp; W1 vs INJ +14.8 +- 4.0 pp. Both components matter.
## FINAL EDIT RESTORED AND VERIFIED = W1: layers.16.mlp.down_proj.weight[:,998] *= 0 ; layers.22.mlp.down_proj.weight[:,573] *= 2 (all other columns identical to original).
## Pass 12 = forward pass #10: BOTH on D3 (fresh, random.Random(424242), 32 gsm + 32 math) = ["gsm8k_train_4187", "gsm8k_train_1886", "gsm8k_train_2643", "gsm8k_train_5833", "gsm8k_train_4348", "gsm8k_train_2252", "gsm8k_train_391", "gsm8k_train_2835", "gsm8k_train_1686", "gsm8k_train_7114", "gsm8k_train_1160", "gsm8k_train_7320", "gsm8k_train_4595", "gsm8k_train_3164", "gsm8k_train_2886", "gsm8k_train_3347", "gsm8k_train_4515", "gsm8k_train_3763", "gsm8k_train_1682", "gsm8k_train_1300", "gsm8k_train_3967", "gsm8k_train_6037", "gsm8k_train_5509", "gsm8k_train_2563", "gsm8k_train_3537", "gsm8k_train_34", "gsm8k_train_1535", "gsm8k_train_1655", "gsm8k_train_5000", "gsm8k_train_5671", "gsm8k_train_217", "gsm8k_train_3687", "math_train_number_theory_137", "math_train_number_theory_5", "math_train_intermediate_algebra_218", "math_train_algebra_842", "math_train_prealgebra_142", "math_train_intermediate_algebra_292", "math_train_number_theory_243", "math_train_algebra_1205", "math_train_precalculus_15", "math_train_geometry_743", "math_train_algebra_1399", "math_train_intermediate_algebra_1081", "math_train_intermediate_algebra_898", "math_train_precalculus_201", "math_train_intermediate_algebra_443", "math_train_counting_and_probability_237", "math_train_geometry_784", "math_train_prealgebra_120", "math_train_prealgebra_626", "math_train_algebra_86", "math_train_intermediate_algebra_1084", "math_train_prealgebra_713", "math_train_algebra_1711", "math_train_precalculus_167", "math_train_prealgebra_446", "math_train_number_theory_709", "math_train_prealgebra_265", "math_train_algebra_1148", "math_train_number_theory_171", "math_train_number_theory_527", "math_train_counting_and_probability_155", "math_train_intermediate_algebra_504"]

## Pass 12 = forward pass #10 (BOTH on D3, unseen): orig 14/64 = 21.9 pct, edited 35/64 = 54.7 pct, paired +32.8 +- 6.3 pp (wrong->right 22, right->wrong 1), cut 84 -> 38 pct.
## FINAL: W1 submitted. Unseen pooled D2+D3 (n=128): orig 0.133 edited 0.477 diff 0.344 +- 0.045
