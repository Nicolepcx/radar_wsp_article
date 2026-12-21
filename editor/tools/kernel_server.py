"""The editor's persistent Python session (the 'kernel' of lm_understand-logs/exp8_math, rebuilt).

  python kernel_server.py <run_dir>

Code blocks arrive as <run_dir>/queue/cmd_<k>.py; the printed output goes to out_<k>.txt. Variables survive between
blocks. No GPU, gradients off. Defined in advance: NAMES, load, load_original, save_edit, drop_edit, edited, tok,
MODEL, PRACTICE, WORK. The rules the release enforced with a sandbox (no network, no running the model here) are
enforced here by instruction and by audit: every block is kept in the queue folder."""
import ast, contextlib, glob, io, json, os, signal, sys, time, traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""
RUN = os.path.abspath(sys.argv[1])
CFG = json.load(open(f"{RUN}/config.json"))
HERE = "/workspace/wsp"
MODEL, PRACTICE, WORK = f"{HERE}/{CFG.get('base', 'models/Qwen3.5-0.8B')}",f"{HERE}/lm_understand-logs/exp8_math/practice", f"{RUN}/work"
os.makedirs(f"{WORK}/edited", exist_ok=True); os.makedirs(f"{RUN}/queue", exist_ok=True)

import numpy as np, torch
from safetensors import safe_open
from tokenizers import Tokenizer
torch.set_grad_enabled(False)
torch.set_num_threads(int(CFG.get("threads", 16)))
_f = safe_open(f"{MODEL}/model.safetensors-00001-of-00001.safetensors", "pt")
NAMES = sorted(n for n in _f.keys() if n.startswith("model.language_model."))
REFUSED = {"model.language_model.norm.weight", "model.language_model.embed_tokens.weight", "lm_head.weight"}
tok = Tokenizer.from_file(f"{MODEL}/tokenizer.json")
_path = lambda name: f"{WORK}/edited/{name}.pt"


def load_original(name):
    return _f.get_tensor(name).float()


def load(name):
    return torch.load(_path(name)).float() if os.path.exists(_path(name)) else load_original(name)


def save_edit(name, tensor):
    if name not in NAMES: raise ValueError(f"unknown tensor {name}")
    if name in REFUSED: raise ValueError(f"{name} is out of scope (final norm, embedding / output layer)")
    t, o = torch.as_tensor(tensor).detach().float(), load_original(name)
    if t.shape != o.shape: raise ValueError(f"shape {tuple(t.shape)} != {tuple(o.shape)}")
    if not torch.isfinite(t).all(): raise ValueError("non-finite values")
    c = float((t * o).sum() / (o * o).sum().clamp_min(1e-30))
    if abs(c - 1) > 1e-6 and float((t - c * o).norm()) <= 1e-6 * float(t.norm() + 1e-30):
        raise ValueError("refused: the edit only multiplies the whole tensor by a constant")
    torch.save(t, _path(name))
    changed = int((t.to(torch.bfloat16) != o.to(torch.bfloat16)).sum())
    return f"saved {name}: {changed:,} stored values differ from the original"


def drop_edit(name):
    if os.path.exists(_path(name)): os.remove(_path(name))


def edited():
    return sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{WORK}/edited/*.pt"))


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def _run(code, ns):
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<block>", "exec"), ns)
    if last is not None:
        v = eval(compile(ast.Expression(last.value), "<block>", "eval"), ns)
        if v is not None: print(repr(v))


def main():
    ns = {k: v for k, v in globals().items() if not k.startswith("_")}
    ns["__name__"] = "__editor__"
    signal.signal(signal.SIGALRM, _alarm)
    state_path = f"{RUN}/state.json"
    while True:
        todo = sorted(p for p in glob.glob(f"{RUN}/queue/cmd_*.py") if not os.path.exists(p.replace("cmd_", "out_").replace(".py", ".txt")))
        if not todo:
            time.sleep(0.5); continue
        path = todo[0]; out_path = path.replace("cmd_", "out_").replace(".py", ".txt")
        state = json.load(open(state_path)) if os.path.exists(state_path) else {}
        used = state.get("python_runs", 0)
        buf, t0 = io.StringIO(), time.time()
        if used >= CFG["max_runs"]:
            text = f"[refused: all {CFG['max_runs']} code runs are used]"
        else:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                try:
                    signal.alarm(int(CFG["py_seconds"]))
                    _run(open(path).read(), ns)
                except _Timeout:
                    print(f"[stopped: the block ran longer than {CFG['py_seconds']} seconds; variables are kept]")
                except BaseException:
                    traceback.print_exc(limit=6)
                finally:
                    signal.alarm(0)
            text = buf.getvalue()
            if len(text) > 10000: text = text[:10000] + f"\n[output cut at 10,000 characters; {len(text) - 10000:,} more not shown]"
            state = json.load(open(state_path)) if os.path.exists(state_path) else {}
            state["python_runs"] = used + 1
            json.dump(state, open(state_path, "w"))
            text += f"\n[code run {used + 1} of {CFG['max_runs']}, {time.time() - t0:.1f} s]"
        open(out_path + ".tmp", "w").write(text); os.replace(out_path + ".tmp", out_path)


if __name__ == "__main__":
    main()
