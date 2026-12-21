# Save edit: flip the output column of block-23 MLP neuron 3063 (s=2), log to notes
NAME23='model.language_model.layers.23.mlp.down_proj.weight'
def set_edit(s):
    W=load_original(NAME23).clone(); W[:,3063]=(1-s)*W[:,3063]; save_edit(NAME23,W); return W
W=set_edit(2.0)
W0=load_original(NAME23); print(edited(), 'changed entries:',int((W!=W0).sum()),'rel change of tensor norm: %.5f'%float((W-W0).norm()/W0.norm()))
open(f'{WORK}/notes.md','a').write("""- pass 2 (repeat of diag gen) failed OOM in activation step, pass 3 (TF 3 texts) failed OOM; not charged. Lesson: keep TF <= ~2400 padded tokens, avoid gen activations.
- pass 4 (TF original, 2 real transcripts): in looping transcript p(</think>) <= 0.0008 at all 51 line breaks; real closing p=0.41. ' Wait' p 0.18-0.27 where sampled.
- pass 5 (TF original, synthetic-loop text A built from real loop lines + real finished text B, attn 19/23): p(</think>) after 'Ready to write.' 0.67, 'Okay, I'll write the response.' 0.15, 'Yes. The answer is 75.' 0.12, but 'Wait, I'll write the response.' 0.010 -> 0.00005 over 12 repeats; p(' Wait') at next line start 0.25 -> 1.00 with repetition.
  NOTE hidden_24 is POST final norm (logits = hidden_24 @ E). Earlier 'attn23 writes -10 nats' claim was an artefact; withdrawn. Per-head output attribution could not be validated; dropped. Late-MLP single-neuron closing attribution: diffuse; dropped.
  FINDING: block 23 MLP neuron 3063 = verbatim-line-repetition detector: 0.05 at first occurrence of a line, 1.0-1.7 at repeats (line break), up to 2.6 on the following indent; 0.6-0.7 plateau; non-loop tokens (n=2956) mean -0.03 sd 0.10 max 0.7. Its output column suppresses ' Okay','Okay',' OK','OK' (about -1.0 to -1.2 nats per unit act; z=-13.5 vs vocab; all else <0.2). ' Okay' is runner-up to ' Wait' at loop line starts.
- EDIT v1: layers.23.mlp.down_proj.weight[:,3063] <- (1-s)*orig, s=2 (flip). To be tested TF (pass 6).
""")
