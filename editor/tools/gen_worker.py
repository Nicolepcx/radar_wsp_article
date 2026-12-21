"""One generation job for the forward-pass tool: answers practice problems (or free prompts) under the evaluation
protocol and grades them.   python gen_worker.py <job.json>"""
import hashlib, json, os, sys
sys.path.insert(0, "/workspace/wsp")
import qwen_eval as E


def main():      # vLLM starts its engine in a spawned process, so nothing may run at import time
    job = json.load(open(sys.argv[1]))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(job["ckpt"])
    items = job["items"]
    prompts = [tok.apply_chat_template([{"role": "user", "content": E.Q.build_prompt(it["problem"]) if it["graded"] else it["problem"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=True) for it in items]
    seed = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:7], 16)       # fixed by the item, the same for both models
    params = [SamplingParams(n=job["n"], **dict(E.THINK, max_tokens=job["max_tokens"], seed=seed(it["id"]))) for it in items]
    llm = LLM(model=job["ckpt"], dtype="bfloat16", kv_cache_memory_bytes=int(job["gpu_mem"] * 18 * 2**30), gpu_memory_utilization=job["gpu_mem"], max_model_len=job["max_tokens"] + 2048, seed=0)
    outs = llm.generate(prompts, params)
    with open(job["out"], "w") as f:
        for it, p, o in zip(items, prompts, outs):
            for j, s in enumerate(o.outputs):
                pred = E.Q.extract(s.text)[0] if it["graded"] else None
                ok = bool(E.Q.is_correct(pred, it["answer"])) if it["graded"] else None
                cut = s.finish_reason == "length"
                kind = None if not it["graded"] or ok else ("cut_at_max_tokens" if cut else "no_answer_finished" if pred is None else "wrong_answer")
                f.write(json.dumps({"id": it["id"], "source": it.get("source"), "sample": j, "prompt": p, "text": s.text,
                                    "tokens": len(s.token_ids), "cut": cut, "extracted": pred, "correct": ok, "failure": kind}) + "\n")


if __name__ == "__main__":
    main()
