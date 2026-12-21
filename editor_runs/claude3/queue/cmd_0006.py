# Weight-only prep: which MLP neurons write directly toward </think>, <|im_end|>, \boxed (logit-lens of down_proj columns)
E = load_original('model.language_model.embed_tokens.weight')
g = load_original('model.language_model.norm.weight')
print(E.shape, float(g.mean()), float(g.std()), float(E.norm(dim=1).mean()))
KEY = {'</think>':248069, '<|im_end|>':248046, 'boxed':76367, '<think>':248068, 'eot':248044}
U = torch.stack([E[i]*g for i in KEY.values()])   # (5,1024) unembed directions incl. final-norm gain
Emean = (E*g).mean(0)
LENS = {}
for L in range(24):
    W = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight')  # (1024,3584)
    S = (U - Emean) @ W        # (5,3584) logit contribution relative to mean token, per unit activation
    LENS[L] = S
    cn = W.norm(dim=0)
    top = S[0].abs().topk(3)
    print(L, 'colnorm mean %.3f'%cn.mean(), '</think> top:', [(int(i), round(float(S[0,i]),3)) for i in top.indices],
          'im_end top:', [(int(i), round(float(S[1,i]),3)) for i in S[1].abs().topk(3).indices])
