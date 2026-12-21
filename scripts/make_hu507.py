"""Rebuild the 'Math (Primary)' edit of Hu et al., arXiv:2611.09382, Appendix C.1, Eq. (3), from the public
Qwen3.5-0.8B weights: W23[:, 507] -= u, where u is the unit-normalised contrast between the effective readouts
of doubt words and progress words, r(t) = E_t * (1 + gamma), gamma = stored final RMSNorm weight."""
import json, os, torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
W = "model.safetensors-00001-of-00001.safetensors"
base = load_file(f"models/Qwen3.5-0.8B/{W}")
tok = AutoTokenizer.from_pretrained("models/Qwen3.5-0.8B")
find = lambda suffix: [n for n in base if n.endswith(suffix)]
emb_name, = find("embed_tokens.weight")
norm_name = "model.language_model.norm.weight"
w_name, = find("layers.23.mlp.down_proj.weight")
A = ["Wait", "However", "But", "Maybe", "Perhaps"]
B = ["Therefore", "Thus", "So", "Now", "The", "First", "Next", "Let"]
ids = lambda ws: [tok.encode(w, add_special_tokens=False)[0] for w in ws]
E, gamma = base[emb_name].float(), base[norm_name].float()
d = (E[ids(A)].mean(0) - E[ids(B)].mean(0)) * (1 + gamma)
u = d / d.norm()
w = base[w_name].float()
new = w.clone(); new[:, 507] -= u
new16 = new.to(base[w_name].dtype)
changed = int((new16 != base[w_name]).sum())
out = dict(base); out[w_name] = new16
os.makedirs("models/hu507", exist_ok=True)
for f in os.listdir("models/Qwen3.5-0.8B"):
    if "safetensors-0" not in f and not os.path.lexists(f"models/hu507/{f}"):
        os.symlink(f"/workspace/wsp/models/Qwen3.5-0.8B/{f}", f"models/hu507/{f}")
save_file(out, f"models/hu507/{W}", metadata={"format": "pt"})
print(json.dumps({"tensor": w_name, "shape": list(w.shape), "dtype": str(base[w_name].dtype), "emb": emb_name, "norm": norm_name,
                  "gamma_mean": float(gamma.mean()), "gamma_min": float(gamma.min()), "gamma_max": float(gamma.max()),
                  "ids_A": dict(zip(A, ids(A))), "ids_B": dict(zip(B, ids(B))),
                  "tokens_per_word": {w_: len(tok.encode(w_, add_special_tokens=False)) for w_ in A + B},
                  "changed_bf16_values": changed, "paper_says": 1023,
                  "col507_norm_before": float(w[:, 507].norm()), "col507_norm_after": float(new[:, 507].norm()),
                  "other_columns_changed": int((new16 != base[w_name]).any(0).sum()) - 1}, indent=1))
