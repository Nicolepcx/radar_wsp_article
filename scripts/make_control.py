"""Random-direction control for the 50-pass edit: same tensors, same 64 columns, same per-column
change norm, but each column is moved along a random direction instead of the edit direction."""
import json, os, torch
from safetensors.torch import load_file, save_file
W = "model.safetensors-00001-of-00001.safetensors"
base = load_file(f"models/Qwen3.5-0.8B/{W}")
ed = load_file(f"models/p50c/{W}")
g = torch.Generator().manual_seed(0)
out = dict(base); info = {}
for name in base:
    if not torch.equal(base[name], ed[name]):
        b, e = base[name].float(), ed[name].float()
        d = e - b
        cols = (d.abs().sum(0) > 0).nonzero().flatten()
        D = d[:, cols]
        s = torch.linalg.svdvals(D)
        u = torch.linalg.svd(D, full_matrices=False)[0][:, 0]
        r = torch.randn(b.shape[0], generator=g); r = r - (r @ u) * u; r = r / r.norm()
        # each changed column: same norm of change, sign as in the edit (projection on u), direction r
        coef = u @ D
        resid = (D - torch.outer(u, coef)).norm() / D.norm()
        ctrl = b.clone(); ctrl[:, cols] += torch.outer(r, D.norm(dim=0) * torch.sign(coef))
        out[name] = ctrl.to(base[name].dtype)
        info[name] = {"columns": len(cols), "top_singular_share": float(s[0]**2 / (s**2).sum()), "rank1_residual": float(resid),
                      "rel_change_edit": float(D.norm() / b.norm()), "rel_change_ctrl": float((out[name].float() - b).norm() / b.norm()),
                      "cos_r_u": float(r @ u), "col_norm_ratio_change_over_base": float((D.norm(dim=0) / b[:, cols].norm(dim=0)).mean())}
os.makedirs("models/p50c_randdir", exist_ok=True)
for f in os.listdir("models/Qwen3.5-0.8B"):
    if "safetensors-0" not in f and not os.path.exists(f"models/p50c_randdir/{f}"):
        os.symlink(f"/workspace/wsp/models/Qwen3.5-0.8B/{f}", f"models/p50c_randdir/{f}")
save_file(out, f"models/p50c_randdir/{W}", metadata={"format": "pt"})
print(json.dumps(info, indent=1))
