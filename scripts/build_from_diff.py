"""Rebuild an edited checkpoint from a reference checkpoint and a diff written by make_diff.py.
  python build_from_diff.py REFERENCE_DIR DIFF.safetensors OUT_DIR
Example: python build_from_diff.py models/Qwen3.5-0.8B edits/p50c.safetensors models/p50c
         python build_from_diff.py models/claude1 edits/claude2_vs_claude1.safetensors models/claude2"""
import glob, os, shutil, sys
from safetensors.torch import load_file, save_file

ref, diff, out = sys.argv[1:4]
ref = os.path.realpath(ref); os.makedirs(out, exist_ok=True)
for f in os.listdir(ref):
    if not f.endswith(".safetensors") and os.path.isfile(os.path.join(ref, f)): shutil.copy(os.path.join(ref, f), os.path.join(out, f))
w = glob.glob(ref + "/*.safetensors")[0]; t = load_file(w); d = load_file(diff)
assert set(d) <= set(t), "diff has tensors the reference does not"
for k, v in d.items():
    assert t[k].shape == v.shape and t[k].dtype == v.dtype, k
    t[k] = v
save_file(t, os.path.join(out, os.path.basename(w)), metadata={"format": "pt"}); print("built", out, "with", len(d), "replaced tensors")
