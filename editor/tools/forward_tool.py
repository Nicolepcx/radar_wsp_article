"""The editor's forward-pass tool (generation and teacher-forced requests of lm_understand-logs/exp8_math, rebuilt).

  python forward_tool.py <run_dir> <pass id>     reads passes/req_<id>.json, writes passes/res_<id>.json

A request that fails does not count against the budget. All GPU work is done while holding gpu_slot.lock."""
import glob, json, os, subprocess, sys, time
import numpy as np

HERE = "/workspace/wsp"
RUN, PID = os.path.abspath(sys.argv[1]), sys.argv[2]
CFG = json.load(open(f"{RUN}/config.json"))
WORK, BASE = f"{RUN}/work", f"{HERE}/{CFG.get('base', 'models/Qwen3.5-0.8B')}"   # "base": the model this round starts from
WFILE = "model.safetensors-00001-of-00001.safetensors"
PY = "/root/vllm-env/bin/python"
ENV = dict(os.environ, PATH="/root/vllm-env/bin:" + os.environ["PATH"])
GPU = ["flock", f"{HERE}/gpu_slot.lock"]


def build_edited():
    import torch
    from safetensors.torch import load_file, save_file
    edits = sorted(glob.glob(f"{WORK}/edited/*.pt"))
    if not edits:
        raise ValueError("there are no edits: save one with save_edit first, or use \"model\": \"original\"")
    out = load_file(f"{BASE}/{WFILE}")
    for p in edits:
        name = os.path.basename(p)[:-3]
        out[name] = torch.load(p).to(out[name].dtype)
    d = f"{RUN}/ckpt_edited"; os.makedirs(d, exist_ok=True)
    for f in os.listdir(BASE):
        if "safetensors-0" not in f and not os.path.lexists(f"{d}/{f}"):
            os.symlink(f"{BASE}/{f}", f"{d}/{f}")
    save_file(out, f"{d}/{WFILE}", metadata={"format": "pt"})
    return d


def practice():
    rows = {}
    for fn in ("gsm8k_train", "math_train", "aime"):
        for l in open(f"{HERE}/lm_understand-logs/exp8_math/practice/{fn}.jsonl"):
            r = json.loads(l); rows[r["id"]] = r
    return rows


def run(cmd, log):
    with open(log, "a") as f:
        if subprocess.call(cmd, cwd=HERE, env=ENV, stdout=f, stderr=subprocess.STDOUT) != 0:
            raise RuntimeError("the job failed: " + open(log).read()[-800:])


def summarise(path):
    rows = [json.loads(l) for l in open(path)]
    g = [r for r in rows if r["correct"] is not None]
    by = {}
    for r in g: by.setdefault(r["source"], []).append(r["correct"])
    return rows, {"file": path.replace(WORK, "WORK"), "generations": len(rows), "graded": len(g),
                  "accuracy": round(float(np.mean([r["correct"] for r in g])), 4) if g else None,
                  "accuracy_by_source": {k: round(float(np.mean(v)), 4) for k, v in by.items()},
                  "mean_tokens": round(float(np.mean([r["tokens"] for r in rows]))),
                  "cut_share": round(float(np.mean([r["cut"] for r in rows])), 4),
                  "failures": {k: sum(r["failure"] == k for r in g) for k in ("wrong_answer", "no_answer_finished", "cut_at_max_tokens")}}


def activations(rows, ckpt, spec, out_dir, log):
    layers, mlp = [int(l) for l in spec.get("layers", [])], bool(spec.get("mlp"))
    job = f"{out_dir}/job.json"; os.makedirs(out_dir, exist_ok=True)
    json.dump({"weights": ckpt, "prompts": [r["prompt"] for r in rows], "answers": [r["text"] for r in rows], "layers": layers, "mlp": mlp}, open(job, "w"))
    code = ("import json,sys;sys.path.insert(0,'/workspace/wsp');import probe;j=json.load(open(sys.argv[1]));"
            "probe.answer_activations(j['weights'],j['prompts'],j['answers'],sys.argv[2],layers=j['layers'],mlp=j['mlp'])")
    run(GPU + [PY, "-c", code, job, f"{out_dir}/parts"], log)
    files = {}
    for kind, names in (("hidden", [f"hidden_{l}" for l in layers]), ("mlp", [f"mlp_act_{l - 1}" for l in layers if l >= 1] if mlp else [])):
        for w in ("last_prompt", "answer_mean"):
            if names:
                arr = np.stack([np.load(f"{out_dir}/parts/{n}_{w}.npy") for n in names], axis=1)
                np.save(f"{out_dir}/{kind}_{w}.npy", arr); files[f"{kind}_{w}.npy"] = list(arr.shape)
    json.dump({"hidden_layers": layers, "mlp_blocks": [l - 1 for l in layers if l >= 1] if mlp else [],
               "note": "hidden layer l: 0 = embeddings, l = output of block l-1; mlp block b = input of blocks[b].mlp.down_proj; "
                       "last_prompt = at the last prompt token; answer_mean = mean over the answer's first 8,192 tokens",
               "samples": [{"row": i, "id": r["id"], "sample": r["sample"], "correct": r["correct"], "cut": r["cut"], "tokens": r["tokens"]}
                           for i, r in enumerate(rows)]}, open(f"{out_dir}/index.json", "w"), indent=1)
    subprocess.call(["rm", "-rf", f"{out_dir}/parts", job])
    return {"dir": out_dir.replace(WORK, "WORK") + "/", "files": files}


def generate(req, log):
    which = req.get("model", "original")
    models = ["original", "edited"] if which == "both" else [which]
    prob, n = practice(), int(req.get("n", 1))
    items = [dict(prob[i], graded=True) for i in req.get("problems", [])]
    items += [{"id": f"prompt_{i}", "source": "prompt", "problem": p, "graded": False} for i, p in enumerate(req.get("prompts", []))]
    cap = CFG["max_gens"] // (2 if which == "both" else 1)
    if not items: raise ValueError("no problems or prompts given")
    if len(items) * n > cap: raise ValueError(f"{len(items)} items x {n} samples is more than {cap} generations{' per model' if which == 'both' else ''}")
    mt = min(int(req.get("max_tokens", 32768)), 32768)
    ckpts = {"original": BASE, **({"edited": build_edited()} if which != "original" else {})}
    res, rows = {"type": "generate", "model": which}, {}
    for m in models:
        suffix = f"_{m}" if which == "both" else ""
        out = f"{WORK}/gen_{PID}{suffix}.jsonl"; job = f"{RUN}/passes/job_{PID}_{m}.json"
        json.dump({"ckpt": ckpts[m], "items": items, "n": n, "max_tokens": mt, "out": out, "gpu_mem": CFG["gpu_mem"]}, open(job, "w"))
        run(GPU + [PY, f"{HERE}/editor_tools/gen_worker.py", job], log)
        rows[m], s = summarise(out)
        if req.get("activations"):
            s["activations"] = activations(rows[m], ckpts[m], req["activations"], f"{WORK}/gen_{PID}_acts{suffix}", log)
        if which == "both": res[m] = s
        else: res.update(s)
    if which == "both":
        acc = lambda rs: {i: np.mean([r["correct"] for r in rs if r["id"] == i]) for i in {r["id"] for r in rs if r["correct"] is not None}}
        a, b = acc(rows["original"]), acc(rows["edited"])
        d = np.array([b[i] - a[i] for i in sorted(a)])
        pairs = list(zip([r["correct"] for r in rows["original"]], [r["correct"] for r in rows["edited"]]))
        res["paired"] = {"items": len(d), "accuracy_difference_edited_minus_original": round(float(d.mean()), 4) if len(d) else None,
                         "standard_error": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4) if len(d) > 1 else None,
                         "wrong_to_right": sum(x is False and y is True for x, y in pairs), "right_to_wrong": sum(x is True and y is False for x, y in pairs)}
    return res


def teacher_forced(req, log):
    which = req.get("model", "original")
    if which not in ("original", "edited"): raise ValueError("teacher_forced takes \"model\": \"original\" or \"edited\"")
    r = {k: req[k] for k in ("texts", "chats", "enable_thinking", "return") if k in req}
    r.update(type="teacher_forced", weights=BASE if which == "original" else build_edited())
    job, out = f"{RUN}/passes/job_{PID}.json", f"{WORK}/fwd_{PID}"
    json.dump(r, open(job, "w"))
    run(GPU + [PY, f"{HERE}/probe.py", job, out], log)
    meta = json.load(open(f"{out}/meta.json"))
    return {"type": "teacher_forced", "model": which, "dir": out.replace(WORK, "WORK") + "/", "texts": meta["texts"],
            "tokens_total": meta["tokens_total"], "files": {k: v["shape"] for k, v in meta["files"].items()}, "conventions": meta["conventions"]}


def main():
    t0, state_path, res_path = time.time(), f"{RUN}/state.json", f"{RUN}/passes/res_{PID}.json"
    req = json.load(open(f"{RUN}/passes/req_{PID}.json"))
    used = (json.load(open(state_path)) if os.path.exists(state_path) else {}).get("forward_passes", 0)
    try:
        if used >= CFG["max_passes"]: raise ValueError(f"all {CFG['max_passes']} forward passes are used")
        res = (generate if req.get("type") == "generate" else teacher_forced)(req, f"{RUN}/passes/log_{PID}.txt")
        state = json.load(open(state_path)) if os.path.exists(state_path) else {}
        state["forward_passes"] = state.get("forward_passes", 0) + 1
        json.dump(state, open(state_path, "w"))
        res.update(ok=True, s=round(time.time() - t0, 1), forward_passes_used=state["forward_passes"], forward_passes_total=CFG["max_passes"])
    except Exception as e:
        res = {"ok": False, "error": str(e)[:1500], "note": "a failed request does not count against the budget"}
    json.dump(res, open(res_path + ".tmp", "w"), indent=1); os.replace(res_path + ".tmp", res_path)


if __name__ == "__main__":
    main()
