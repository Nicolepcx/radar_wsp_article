# Weight analysis: q_proj layout (query vs gate rows) and coherence of gate rows per head (can one direction close a head's gate?)
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 4 = forward pass #2 (TF edited, H7 heads zeroed, same 2 texts)
- in-loop mean logprob/token: algebra -.04..-.06 -> -.22..-.34 ; gsm -.004..-.09 -> -.18..-.29 ; cycle-min logprob ~ -1.2..-1.5 (base -.05..-.6); top1==loop token only 91% of positions (base 100%).
- collateral: pre-loop mean logprob algebra -.335 -> -.403, gsm -.526 -> -.680.
- => induction heads are necessary for loop lock-in (causal). Pass 5 = forward pass #3: generation edited (H7x0) on D1, to pair with gen_1.
""")
for L in (15,23):
    Q=load_original(f'model.language_model.layers.{L}.self_attn.q_proj.weight'); rn=Q.norm(dim=1)
    print('L',L,'q_proj row-norm mean per 256-row block:', [round(float(rn[b*256:(b+1)*256].mean()),3) for b in range(16)])
    qn=load_original(f'model.language_model.layers.{L}.self_attn.q_norm.weight'); kn=load_original(f'model.language_model.layers.{L}.self_attn.k_norm.weight')
    print('   q_norm mean %.3f k_norm mean %.3f'%(qn.mean(),kn.mean()))
