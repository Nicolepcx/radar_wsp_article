"""Store an edited checkpoint as the tensors that differ from a reference checkpoint.
  python make_diff.py REFERENCE_DIR EDITED_DIR OUT.safetensors
The diff holds the full new value of every changed tensor (not a delta)."""
import glob, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file

ref, ed, out = sys.argv[1:4]
a = safe_open(glob.glob(ref + "/*.safetensors")[0], "pt"); b = safe_open(glob.glob(ed + "/*.safetensors")[0], "pt")
assert set(a.keys()) == set(b.keys())
d = {k: t for k in b.keys() if not torch.equal(t := b.get_tensor(k), a.get_tensor(k))}
save_file(d, out); print(len(d), "tensors differ:", list(d))
