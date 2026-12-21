"""A retry loop with precise feedback, as one LangGraph graph per problem. Needs a vLLM server.

  python harness_retry.py --served NAME --port PORT --set math500|gsm8k|ifeval --thinking 0|1 --ids IDS.json --out FILE.jsonl
         [--feedback precise|none] [--budgets 4096 | 4096,8192,16384,32768] [--attempts 4] [--loop-stop 1] [--rep 0]

The loop: attempt -> validate -> (stop | attempt again). Each attempt is a fresh one-turn conversation.
  validate, maths   an attempt is valid if it finished and has a \\boxed{} answer. The loop stops when two valid attempts
                    agree (the stop rule of the plain agreement harness), or after --attempts. The reference answer is
                    never used by the loop.
  validate, IFEval  an attempt is valid if the benchmark's own checkers say every instruction was followed. The validator
                    is the grader here, so this arm is an upper bound for a harness that writes its own checks.
  --feedback precise  the next attempt's prompt names what failed in the previous one and quotes it:
                        loop      the stream was stopped in a verbatim loop: the repeated line and the work before it
                        cut       the token budget ran out: how many re-checks were started and the last lines reached
                        nobox     it finished without a \\boxed{} answer: its last lines
                        disagree  two valid attempts gave different answers: both answers
                        ifeval    the instructions that were not followed, in the benchmark's wording
  --feedback none     the same loop, stops and budgets, but every retry is a fresh sample of the original prompt.
  --budgets           new-token budget per attempt; the last value repeats. One value = constant budget.
"""
import argparse, asyncio, json, operator, os, re, sys, types
from typing import Annotated, TypedDict

sys.path.append(os.environ.get("LG_SITE", "/root/lg_site"))
import httpx
from langgraph.graph import END, START, StateGraph

_stub = types.ModuleType("mcqa"); _stub.loop_signals = lambda text: {"repetitive_end": None}; sys.modules["mcqa"] = _stub
sys.path.insert(0, os.environ.get("EXP8_CODE", "/workspace/wsp/lm_understand-logs/exp8_math/code"))
import mathqa as Q  # noqa: E402

THINK = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
NOTHINK = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
DOUBT = re.compile(r"^\s*(Wait|However|Actually|But wait|Hmm|Let me re|Let's re|Let me double|Let's double|Alternatively)", re.I | re.M)

norm = lambda p: re.sub(r"\s+", "", p)
quote = lambda t: "\n".join("> " + l for l in t.strip().splitlines() if l.strip())


def tail(text, n=1000):
    t = text.strip()
    return ("[...] " if len(t) > n else "") + t[-n:]


def loop_parts(text):
    """The line a looping attempt repeats, and the end of the work before its first occurrence."""
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 8]
    for l in reversed(lines[-60:]):
        if lines.count(l) >= 3:
            return l[:300], tail(text[:text.find(l)], 800)
    return None, None


FB = {
    "loop": ("Feedback on your previous attempt at this problem: it did not reach a final answer. After {tokens} tokens it kept "
             "repeating this line and was stopped:\n{line}\nThe work before the repetition ended like this:\n{excerpt}\n"
             "Use what is correct in that work, do not repeat any line, and finish: give the final answer in \\boxed{{}}."),
    "cut": ("Feedback on your previous attempt at this problem: it did not reach a final answer within {tokens} tokens. "
            "It started {doubts} re-checks (lines beginning with Wait, However, Actually and similar). Its last lines were:\n{excerpt}\n"
            "Solve the problem again more directly: one derivation, at most one check, then the final answer in \\boxed{{}}."),
    "nobox": ("Feedback on your previous attempt at this problem: it ended without a final answer in \\boxed{{}}. Its last lines were:\n"
              "{excerpt}\nGive the final answer in \\boxed{{}}."),
    "disagree": ("Feedback on your previous attempts at this problem: they ended with different final answers: {cands}. They cannot "
                 "all be right. Solve the problem again from the start, then give the correct final answer in \\boxed{{}}."),
    "ifeval": ("Feedback on your previous answer to this request: it did not follow {n} of the instructions:\n{items}\n"
               "Write the answer again so that every instruction in the request is followed."),
    "ifeval_cut": ("Feedback on your previous answer to this request: it was not finished within {tokens} tokens{why}. "
                   "Write the complete answer again, shorter, following every instruction in the request."),
}


def ifeval_check(row, resp):
    """-> list of (followed, description) per instruction, with the benchmark's checkers."""
    sys.path.insert(0, os.environ.get("IFEVAL_LIB", "/workspace/wsp/ifeval_lib"))
    import instructions_registry as IR
    out = []
    for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
        ins = IR.INSTRUCTION_DICT[iid](iid)
        desc = ins.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = ins.get_instruction_args()
        if args and "prompt" in args: desc = ins.build_description(prompt=row["problem"])
        out.append((bool(resp) and bool(ins.check_following(resp)), desc))
    return out


class S(TypedDict):
    row: dict
    idx: int
    attempts: Annotated[list, operator.add]
    feedback: str
    fb_kind: str
    done: bool
    final: dict


def build(a, cl, sem):
    base, sampling = f"http://localhost:{a.port}", (THINK if a.thinking else NOTHINK)
    maths = a.set != "ifeval"

    async def ids_of(user):
        r = await cl.post(base + "/tokenize", json={"model": a.served, "messages": [{"role": "user", "content": user}], "add_generation_prompt": True,
                                                    "chat_template_kwargs": {"enable_thinking": bool(a.thinking)}})
        return r.json()["tokens"]

    async def tok(text):
        return (await cl.post(base + "/tokenize", json={"model": a.served, "prompt": text, "add_special_tokens": False})).json()["tokens"]

    async def gen(prompt_ids, max_tokens, seed):
        """Stream one completion; with --loop-stop, end it when the text ends in a verbatim loop. -> text, finish, tokens."""
        text, finish, n, usage = "", None, 0, None
        body = dict(sampling, model=a.served, prompt=prompt_ids, max_tokens=max_tokens, seed=seed, stream=True, stream_options={"include_usage": True})
        async with sem:
            async with cl.stream("POST", base + "/v1/completions", json=body) as r:
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]": continue
                    d = json.loads(line[6:])
                    if d.get("usage"): usage = d["usage"]["completion_tokens"]
                    for c in d.get("choices", []):
                        text += c.get("text") or ""; finish = c.get("finish_reason") or finish; n += 1
                    if a.loop_stop and n % 256 == 0 and finish is None:
                        if Q.loop_signals(" ".join(text.split()[-1300:]))["verbatim_loop_end"]: finish = "loop"; break
        tokens = usage if usage is not None and finish != "loop" else len(await tok(text))
        return text, finish, tokens

    def task(st): return Q.build_prompt(st["row"]["problem"]) if maths else st["row"]["problem"]

    async def attempt(st):
        i = len(st["attempts"])
        user = task(st) + (("\n\n" + st["feedback"]) if st.get("feedback") else "")
        pid = await ids_of(user)
        budget = a.budgets[min(i, len(a.budgets) - 1)]
        text, finish, tokens = await gen(pid, budget, 100000 * a.rep + 1000 * st["idx"] + i)
        rec = {"i": i, "finish": finish, "tokens": tokens, "prompt_tokens": len(pid), "budget": budget, "fb_kind": st.get("fb_kind") or "",
               "think_closed": "</think>" in text, "text": text}
        if maths:
            rec["pred"] = Q.extract(text)[0] if finish == "stop" else None
            rec["valid"] = rec["pred"] is not None
            rec["correct"] = bool(rec["valid"] and Q.is_correct(rec["pred"], st["row"]["answer"]))      # logged only, never used by the loop
        else:
            resp = text.split("</think>")[-1].strip() if "</think>" in text else ("" if a.thinking else text.strip())
            chk = ifeval_check(st["row"], resp if finish == "stop" else "")
            rec["failed"] = [d for ok, d in chk if not ok]; rec["valid"] = not rec["failed"]; rec["correct"] = rec["valid"]
        return {"attempts": [rec]}

    def failure_feedback(x):
        """Precise feedback on one invalid attempt -> (kind, text)."""
        t = x["text"]
        if not maths:
            if x["finish"] != "stop":
                line, _ = loop_parts(t)
                return "ifeval_cut", FB["ifeval_cut"].format(tokens=x["tokens"], why=(", it kept repeating this line:\n" + quote(line) + "\n") if line else "")
            return "ifeval", FB["ifeval"].format(n=len(x["failed"]), items="\n".join("- " + d for d in x["failed"]))
        if x["finish"] == "loop" or (x["finish"] == "length" and loop_parts(t)[0] and Q.loop_signals(t)["verbatim_loop_end"]):
            line, before = loop_parts(t)
            if line: return "loop", FB["loop"].format(tokens=x["tokens"], line=quote(line), excerpt=quote(before or "(nothing)"))
        if x["finish"] in ("length", "loop"):
            return "cut", FB["cut"].format(tokens=x["tokens"], doubts=len(DOUBT.findall(t)), excerpt=quote(tail(t)))
        return "nobox", FB["nobox"].format(excerpt=quote(tail(t, 600)))

    async def validate(st):
        att = st["attempts"]; last = att[-1]; valid = [x for x in att if x["valid"]]
        if maths:
            agreed = next((x for j, x in enumerate(valid) if any(norm(y["pred"]) == norm(x["pred"]) for y in valid[:j])), None)
            if agreed is not None or len(att) >= a.attempts:
                pick = agreed or (valid[0] if valid else None)
                return {"done": True, "final": {"pred": pick["pred"] if pick else None, "correct": bool(pick and pick["correct"]), "agreed": agreed is not None}}
        elif last["valid"] or len(att) >= a.attempts:
            return {"done": True, "final": {"correct": last["valid"], "agreed": last["valid"]}}
        kind, fb = "", ""
        if a.feedback == "precise":
            if not last["valid"]: kind, fb = failure_feedback(last)
            elif maths and len({norm(x["pred"]) for x in valid}) >= 2:
                cands = []
                for x in valid:
                    if norm(x["pred"]) not in map(norm, cands): cands.append(x["pred"])
                kind, fb = "disagree", FB["disagree"].format(cands="; ".join(f"${c}$" for c in cands))
        return {"done": False, "feedback": fb, "fb_kind": kind}

    g = StateGraph(S)
    g.add_node("attempt", attempt); g.add_node("validate", validate)
    g.add_edge(START, "attempt"); g.add_edge("attempt", "validate")
    g.add_conditional_edges("validate", lambda st: END if st["done"] else "attempt", [END, "attempt"])
    return g.compile()


async def main(a):
    rows = [json.loads(l) for l in open(a.bench)]
    want = json.load(open(a.ids)) if a.ids else list(range(len(rows)))
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    out, sem = open(a.out, "a"), asyncio.Semaphore(a.concurrent)
    async with httpx.AsyncClient(timeout=httpx.Timeout(7200, connect=60), limits=httpx.Limits(max_connections=a.concurrent + 16)) as cl:
        graph = build(a, cl, sem)

        async def one(i):
            if rows[i]["id"] in done: return
            st = await graph.ainvoke({"row": rows[i], "idx": i, "attempts": [], "feedback": "", "fb_kind": "", "done": False, "final": {}})
            out.write(json.dumps({"id": rows[i]["id"], "idx": i, "answer": rows[i].get("answer"), "set": a.set, "thinking": bool(a.thinking), "served": a.served,
                                  "feedback": a.feedback, "budgets": a.budgets, "rep": a.rep, "final": st["final"], "attempts": st["attempts"]}) + "\n")
            out.flush(); print("DONE", i, [(x["finish"], x["fb_kind"]) for x in st["attempts"]], st["final"].get("correct"), flush=True)

        await asyncio.gather(*[one(i) for i in want])
    print("ALL_DONE", a.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--served", required=True); ap.add_argument("--port", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="math500", choices=["math500", "gsm8k", "ifeval"]); ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--feedback", default="precise", choices=["precise", "none"]); ap.add_argument("--budgets", default="")
    ap.add_argument("--attempts", type=int, default=4); ap.add_argument("--loop-stop", type=int, default=1); ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--bench", default=""); ap.add_argument("--ids", default="", help="JSON list of row indices")
    ap.add_argument("--concurrent", type=int, default=48)
    a = ap.parse_args()
    a.bench = a.bench or f"/workspace/wsp/bench/{a.set}.jsonl"
    a.budgets = [int(x) for x in (a.budgets or ("32768" if a.thinking else "4096")).split(",")]
    asyncio.run(main(a))
