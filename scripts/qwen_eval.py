"""Scaled-down MATH-500 evaluation of a Qwen3.5-0.8B checkpoint, following
lm_understand-logs/exp8_math/code/evaluate.py (same prompt, chat template,
extraction and math-verify grading), with every knob we vary exposed.

  python qwen_eval.py --ckpt DIR --out DIR --name base_think [--thinking 1]
      [--set math500|gsm8k|ifeval] [--split test] [--think-budget 2048] [--system TEXT] [--every 5] [--samples 2] [--max-tokens 32768]
      [--sampling '{"repetition_penalty": 1.1}'] [--suffix "extra instruction"]
"""
import argparse
import json
import os
import sys
import time
import types

# the released mathqa.py imports a module (mcqa) that is not in the release; we only need
# its extraction and checker, so give it a stub for that import.
_stub = types.ModuleType("mcqa")
_stub.loop_signals = lambda text: {"repetitive_end": None}
sys.modules["mcqa"] = _stub
sys.path.insert(0, os.environ.get("EXP8_CODE", "/workspace/wsp/lm_understand-logs/exp8_math/code"))
import mathqa as Q  # noqa: E402

THINK = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5, "seed": 0}
NOTHINK = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "seed": 0}


def load_set(name, every):
    """math500 (HuggingFaceH4/MATH-500, 500) or gsm8k (openai/gsm8k test, 1,319), built as in the release's
    evaluate.py prepare(); every k-th problem is used."""
    path = f"/workspace/wsp/bench/{name}.jsonl"
    if not os.path.exists(path):
        from datasets import load_dataset
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if name == "math500":
            rows = [{"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"],
                     "level": r["level"], "subject": r["subject"]}
                    for r in load_dataset("HuggingFaceH4/MATH-500", split="test")]
        elif name == "ifeval":
            # Hu et al. (arXiv:2611.09382, App. B): the 541 official prompts sorted by key and shuffled with
            # random.Random(20261104); the first 270 are their development split, the other 271 their test split.
            import random
            rows = sorted(load_dataset("google/IFEval", split="train"), key=lambda r: int(r["key"]))
            random.Random(20261104).shuffle(rows)
            rows = [{"id": f"ifeval_{r['key']}", "problem": r["prompt"], "answer": None, "split": "dev" if i < 270 else "test",
                     "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]} for i, r in enumerate(rows)]
        else:
            rows = [{"id": f"gsm8k_test_{i}", "problem": r["question"],
                     "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
                    for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="test"))]
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return [json.loads(l) for l in open(path)][::every]


def grade_ifeval(r, text, thinking):
    """Strict prompt-level IFEval, as in the release's evaluate.py grade_other(): the answer is what follows the
    last </think> (empty if thinking is on and never closed); every instruction must be followed."""
    sys.path.insert(0, os.environ.get("IFEVAL_LIB", "/workspace/wsp/ifeval_lib"))
    import instructions_registry as IR
    resp = text.split("</think>")[-1].strip() if "</think>" in text else ("" if thinking else text.strip())
    follow = []
    for iid, kw in zip(r["instruction_id_list"], r["kwargs"]):
        ins = IR.INSTRUCTION_DICT[iid](iid)
        ins.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = ins.get_instruction_args()
        if args and "prompt" in args:
            ins.build_description(prompt=r["problem"])
        follow.append(bool(resp) and bool(ins.check_following(resp)))
    return all(follow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", default="math500", choices=["math500", "gsm8k", "ifeval"])
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--sampling", default="{}")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--split", default="", help="ifeval only: dev or test (Hu et al.'s partition)")
    ap.add_argument("--think-budget", type=int, default=0,
                    help="harness fix: stop after this many tokens, close the thinking if it is still open, "
                         "then let the model continue for --answer-tokens")
    ap.add_argument("--answer-tokens", type=int, default=2048)
    ap.add_argument("--system", default="", help="system prompt")
    ap.add_argument("--offset", type=int, default=0, help="use problems [offset::every][:limit]")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--full-texts", type=int, default=0, help="1: also write NAME_full.jsonl with every sample's prompt, text and grade")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sampling = dict(THINK if a.thinking else NOTHINK, max_tokens=a.max_tokens)
    sampling.update(json.loads(a.sampling))
    rows = load_set(a.set, 1)[a.offset::a.every]
    if a.limit:
        rows = rows[:a.limit]
    if a.split:
        rows = [r for r in rows if r.get("split") == a.split]
    task = (lambda r: r["problem"]) if a.set == "ifeval" else (lambda r: Q.build_prompt(r["problem"]))
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    prompts = [tok.apply_chat_template(
        ([{"role": "system", "content": a.system}] if a.system else [])
        + [{"role": "user", "content": task(r) + (("\n" + a.suffix) if a.suffix else "")}],
        tokenize=False, add_generation_prompt=True, enable_thinking=bool(a.thinking)) for r in rows]
    # vLLM counts other processes' memory against gpu_memory_utilization, so two instances cannot share a GPU
    # by fraction. For shared runs (--gpu-mem <= 0.5) reserve an explicit cache size instead: fraction x 18 GiB.
    # gpu_memory_utilization is still passed: vLLM refuses to start unless that share of the GPU is free.
    mem = ({"kv_cache_memory_bytes": int(a.gpu_mem * 18 * 2**30), "gpu_memory_utilization": a.gpu_mem} if a.gpu_mem <= 0.5
           else {"gpu_memory_utilization": a.gpu_mem})
    llm = LLM(model=a.ckpt, dtype="bfloat16", max_model_len=a.max_tokens + 2048 + len(a.system or "") // 2, seed=0, **mem)
    t0 = time.time()
    from types import SimpleNamespace as NS
    first = dict(sampling, max_tokens=a.think_budget) if a.think_budget else sampling
    outs = [NS(outputs=[NS(text=s.text, finish_reason=s.finish_reason, token_ids=[0] * len(s.token_ids), forced=False)
                        for s in o.outputs])
            for o in llm.generate(prompts, SamplingParams(n=a.samples, **first))]
    if a.think_budget:
        # every answer that ran into the budget is continued once; if its thinking is still open, the harness closes it
        todo = [(i, s) for i, o in enumerate(outs) for s in o.outputs if s.finish_reason == "length"]
        for _, s in todo:
            if a.thinking and "</think>" not in s.text:
                s.text += "\n</think>\n\n"
                s.forced = True
        if todo:
            more = llm.generate([prompts[i] + s.text for i, s in todo],
                                SamplingParams(n=1, **dict(sampling, max_tokens=a.answer_tokens)))
            for (_, s), o2 in zip(todo, more):
                c = o2.outputs[0]
                s.text += c.text
                s.finish_reason = c.finish_reason
                s.token_ids += [0] * len(c.token_ids)
    secs = time.time() - t0

    per, n, ok, cut, loop, closed, toks = [], 0, 0, 0, 0, 0, 0
    for r, o in zip(rows, outs):
        ss = []
        for s in o.outputs:
            if a.set == "ifeval":
                pred, good = None, grade_ifeval(r, s.text, bool(a.thinking))
            else:
                pred, _ = Q.extract(s.text)
                good = bool(Q.is_correct(pred, r["answer"]))
            is_cut = s.finish_reason == "length"
            lp = bool(Q.loop_signals(s.text)["verbatim_loop_end"])
            ss.append({"correct": good, "cut": is_cut, "tokens": len(s.token_ids), "verbatim_loop_end": lp,
                       "think_closed": "</think>" in s.text, "forced_close": s.forced, "pred": pred if pred is None else pred[:80]})
            n += 1; ok += good; cut += is_cut; loop += lp; closed += "</think>" in s.text; toks += len(s.token_ids)
        per.append({"id": r["id"], "level": r.get("level"), "subject": r.get("subject"), "samples": ss})
    res = {"name": a.name, "set": a.set, "every": a.every, "offset": a.offset, "limit": a.limit, "split": a.split,
           "think_budget": a.think_budget, "answer_tokens": a.answer_tokens if a.think_budget else None, "system": a.system,
           "forced_close_share": sum(s.forced for o in outs for s in o.outputs) / max(1, sum(len(o.outputs) for o in outs)), "ckpt": a.ckpt, "thinking": bool(a.thinking), "sampling": sampling, "suffix": a.suffix,
           "problems": len(rows), "samples": a.samples, "n": n, "acc": ok / n, "cut_share": cut / n,
           "verbatim_loop_share": loop / n, "think_closed_share": closed / n, "mean_tokens": toks / n,
           "tokens_sum": toks, "seconds": round(secs), "tokens_per_second": round(toks / secs)}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"summary": res, "per_problem": per}, open(os.path.join(a.out, a.name + ".json"), "w"))
    with open(os.path.join(a.out, a.name + "_texts.jsonl"), "w") as f:
        for r, o in list(zip(rows, outs))[:15]:
            t = o.outputs[0].text
            f.write(json.dumps({"id": r["id"], "answer": r["answer"], "head": t[:3000], "tail": t[-3000:]}) + "\n")
    if a.full_texts:
        with open(os.path.join(a.out, a.name + "_full.jsonl"), "w") as f:
            for r, o, pr, pp in zip(rows, outs, prompts, per):
                for k, (s, g) in enumerate(zip(o.outputs, pp["samples"])):
                    f.write(json.dumps({"id": r["id"], "sample": k, "answer": r["answer"], "prompt": pr, "text": s.text, **g}) + "\n")
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
