"""Read the original weights and write an edited model.

  import sys; sys.path.insert(0, "/workspace/edit/tools"); import editlib as E
  sd = E.original()                          # {tensor name: torch tensor}, the text model's names start with model.language_model.
  E.save("my_edit", {name: new_tensor})      # writes /workspace/edit/models/my_edit (all other files linked from the original)
  E.changed("my_edit")                       # which tensors differ from the original, and by how much
  E.random_control("my_edit", "my_edit_ctrl")   # same tensors, same entries changed, same size of change per column, random direction

save() accepts tensors of layers 0 to 15 only (model.language_model.layers.0. ... layers.15.), same name, shape and dtype
as the original. The embedding, the final norm and layers 16 to 23 are refused.
The original model for transformers / Captum is at ORIGINAL; an edited model loads the same way from MODELS/<name>.
"""
import os, re, torch
from safetensors.torch import load_file, save_file

ORIGINAL = "/workspace/wsp/models/Qwen3.5-0.8B"
MODELS = "/workspace/edit/models"
FN = "model.safetensors-00001-of-00001.safetensors"
_ok = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


def original(): return load_file(f"{ORIGINAL}/{FN}")


def save(name, edits):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name) or name == "original": raise ValueError("bad model name")
    sd = original()
    for k, v in edits.items():
        m = _ok.match(k)
        if k not in sd or not m or int(m[1]) > 15: raise ValueError(f"out of scope (layers 0 to 15 only): {k}")
        if tuple(v.shape) != tuple(sd[k].shape): raise ValueError(f"shape of {k}: {tuple(v.shape)} != {tuple(sd[k].shape)}")
        if not torch.isfinite(v.float()).all(): raise ValueError(f"non-finite values in {k}")
        sd[k] = v.to(sd[k].dtype).contiguous()
    dst = f"{MODELS}/{name}"; os.makedirs(dst, exist_ok=True)
    save_file(sd, f"{dst}/{FN}", metadata={"format": "pt"})
    for x in os.listdir(ORIGINAL):
        if x != FN and not x.startswith(".") and not os.path.exists(f"{dst}/{x}"): os.symlink(f"{ORIGINAL}/{x}", f"{dst}/{x}")
    return changed(name)


def changed(name):
    a, b = original(), load_file(f"{MODELS}/{name}/{FN}")
    out = {}
    for k in a:
        if not torch.equal(a[k], b[k]):
            d = b[k].float() - a[k].float()
            out[k] = {"entries_changed": int((d != 0).sum()), "of": d.numel(), "relative_change": round(float(d.norm() / a[k].float().norm()), 4)}
    return out


def random_control(name, ctrl, seed=0):
    """Each changed column (or the whole changed vector of a 1-D tensor) keeps its changed entries and the norm of its change,
    but the change points in a random direction."""
    a, b = original(), load_file(f"{MODELS}/{name}/{FN}"); g = torch.Generator().manual_seed(seed); ed = {}
    for k in a:
        if torch.equal(a[k], b[k]): continue
        d = (b[k].float() - a[k].float()); d2 = d if d.dim() > 1 else d[:, None]
        r = torch.randn(d2.shape, generator=g) * (d2 != 0)
        r = r * (d2.norm(dim=0, keepdim=True) / r.norm(dim=0, keepdim=True).clamp_min(1e-12))
        ed[k] = a[k].float() + r.reshape(d.shape)
    return save(ctrl, ed)
