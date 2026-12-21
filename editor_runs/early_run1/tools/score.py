"""Score a model on one problem set and compare it with the original model on the same problems.

  tools/score <model> <set> [--thinking 0|1] [--max-tokens N] [--samples 1..4] [--problems N]

  model   original, or the name of a folder in /workspace/edit/models (written with tools/editlib.py)
  set     math_train (100 MATH-500 problems), math_val (100 other MATH-500 problems),
          gsm_dev (100 GSM8K problems), ife_dev (about 100 IFEval prompts)
Defaults: thinking off, 4,096 new tokens, 4 samples per problem, all problems.
Prints one JSON object: the model's summary, the original's summary on the same setting (run once and cached),
and the paired difference by problem with its standard error. With 4 samples it also scores the attempts harness
(take attempts until two finished answers agree, averaged over all orders of the attempts).
Every sample's full text is saved next to the result file (the "full_texts" path in the output).
A call on an edited model counts against the budget of 40 calls; calls on "original" are free.
"""
import argparse, fcntl, itertools, json, os, subprocess, sys

ROOT, WSP = "/workspace/edit", "/workspace/wsp"
SETS = {"math_train": ["--set", "math500", "--every", "5", "--offset", "3"],
        "math_val": ["--set", "math500", "--every", "5", "--offset", "4"],
        "gsm_dev": ["--set", "gsm8k", "--every", "3", "--offset", "1"],
        "ife_dev": ["--set", "ifeval", "--every", "1", "--split", "dev"]}
BUDGET = 40


def fin(s): return (not s["cut"]) and (s["pred"] is not None)


def agree(order):
    used, seen = 0, []
    for s in order:
        used += s["tokens"]
        if fin(s):
            if any(t["pred"] == s["pred"] for t in seen): return s["correct"], used
            seen.append(s)
    return (seen[0]["correct"] if seen else False), used


def ms(v):
    m = sum(v) / len(v)
    return m, (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1) / len(v)) ** 0.5


def per_problem(d, harness):
    acc, tok = {}, {}
    for p in d["per_problem"]:
        if harness:
            r = [agree(o) for o in itertools.permutations(p["samples"])]
            acc[p["id"]] = sum(a for a, _ in r) / len(r); tok[p["id"]] = sum(t for _, t in r) / len(r)
        else:
            acc[p["id"]] = sum(s["correct"] for s in p["samples"]) / len(p["samples"])
            tok[p["id"]] = sum(s["tokens"] for s in p["samples"]) / len(p["samples"])
    return acc, tok


def run(model, a, name):
    path = f"{ROOT}/results/{name}.json"
    if os.path.exists(path): return path
    ckpt = f"{WSP}/models/Qwen3.5-0.8B" if model == "original" else f"{ROOT}/models/{model}"
    if not os.path.isdir(ckpt): sys.exit(f"no such model folder: {ckpt}")
    limit = a.problems * (2 if a.set == "ife_dev" else 1)      # the IFEval split filter comes after the limit
    cmd = [f"/root/vllm-env/bin/python", "qwen_eval.py", "--ckpt", ckpt, "--out", f"{ROOT}/results", "--name", name, *SETS[a.set],
           "--limit", str(limit), "--thinking", str(a.thinking), "--max-tokens", str(a.max_tokens), "--samples", str(a.samples),
           "--gpu-mem", "0.3", "--full-texts", "1"]
    env = dict(os.environ, PATH="/root/vllm-env/bin:" + os.environ["PATH"], NLTK_DATA=f"{WSP}/nltk_data")
    with open(f"{ROOT}/gpu.lock", "w") as lk:                 # one scoring run at a time
        fcntl.flock(lk, fcntl.LOCK_EX)
        code = subprocess.call(cmd, cwd=WSP, env=env, stdout=open(f"{ROOT}/results/{name}.log", "w"), stderr=subprocess.STDOUT)
    if code != 0 or not os.path.exists(path):
        sys.exit("the scoring run failed (this call does not count); log tail:\n" + open(f"{ROOT}/results/{name}.log").read()[-1500:])
    return path


def brief(d, harness):
    s = d["summary"]; acc, tok = per_problem(d, False)
    out = {"problems": s["problems"], "samples_per_problem": s["samples"],
           "accuracy_percent": round(100 * s["acc"], 1), "standard_error_points": round(100 * ms(list(acc.values()))[1], 1),
           "stopped_at_token_limit_percent": round(100 * s["cut_share"], 1),
           "ends_in_verbatim_repetition_percent": round(100 * s["verbatim_loop_share"], 1),
           "mean_tokens_per_attempt": round(s["mean_tokens"])}
    if s["thinking"]: out["thinking_closed_percent"] = round(100 * s["think_closed_share"], 1)
    if harness:
        ha, ht = per_problem(d, True)
        out["harness_until_two_agree"] = {"accuracy_percent": round(100 * ms(list(ha.values()))[0], 1),
                                          "standard_error_points": round(100 * ms(list(ha.values()))[1], 1),
                                          "mean_tokens_per_answer": round(ms(list(ht.values()))[0])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("set", choices=list(SETS))
    ap.add_argument("--thinking", type=int, default=0, choices=[0, 1]); ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--samples", type=int, default=4, choices=[1, 2, 3, 4]); ap.add_argument("--problems", type=int, default=100)
    a = ap.parse_args()
    a.max_tokens = max(256, min(a.max_tokens, 32768)); a.problems = max(8, min(a.problems, 100))
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    tag = f"{a.set}__{'think' if a.thinking else 'nothink'}__{a.max_tokens}__s{a.samples}__n{a.problems}"
    cpath = f"{ROOT}/results/calls.json"
    calls = json.load(open(cpath)) if os.path.exists(cpath) else []
    new = a.model != "original" and not os.path.exists(f"{ROOT}/results/{a.model}__{tag}.json")
    if new and len(calls) >= BUDGET: sys.exit(f"budget used: {BUDGET} scoring calls on edited models")
    base = json.load(open(run("original", a, f"original__{tag}")))
    harness = a.samples == 4 and a.set != "ife_dev"      # IFEval has no extracted answer to agree on
    out = {"setting": tag, "original": brief(base, harness)}
    if a.model != "original":
        d = json.load(open(run(a.model, a, f"{a.model}__{tag}")))
        if new: calls.append(f"{a.model}__{tag}"); json.dump(calls, open(cpath, "w"))
        out[a.model] = brief(d, harness)
        pa, pt = per_problem(d, False); ba, bt = per_problem(base, False); ids = [i for i in pa if i in ba]
        m, se = ms([pa[i] - ba[i] for i in ids]); tm, tse = ms([pt[i] - bt[i] for i in ids])
        out["paired_edited_minus_original"] = {"problems": len(ids), "accuracy_points": round(100 * m, 1), "standard_error_points": round(100 * se, 1),
                                               "tokens_per_attempt": round(tm), "tokens_standard_error": round(tse)}
        if harness:
            ha, ht = per_problem(d, True); hb, hbt = per_problem(base, True)
            m, se = ms([ha[i] - hb[i] for i in ids]); tm, tse = ms([ht[i] - hbt[i] for i in ids])
            out["paired_with_harness"] = {"accuracy_points": round(100 * m, 1), "standard_error_points": round(100 * se, 1),
                                          "tokens_per_answer": round(tm), "tokens_standard_error": round(tse)}
        out["full_texts"] = f"{ROOT}/results/{a.model}__{tag}_full.jsonl"
        out["scoring_calls_used"] = f"{len(calls)} of {BUDGET}"
    out["original_full_texts"] = f"{ROOT}/results/original__{tag}_full.jsonl"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
