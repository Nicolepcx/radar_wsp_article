"""Score harness_retry.py runs and pair them by problem with each other or with a plain qwen_eval.py run.

  python harness_retry_score.py RUN.jsonl [RUN2.jsonl ...] [--plain EVAL.json] [--pairs]

--plain  a qwen_eval.py result with 4 samples per problem: scored as the plain agreement harness (attempts until two
         finished answers agree, averaged over all orders; for IFEval: attempts until one passes) and paired with every run.
--pairs  also pair every run with every other run.
"""
import argparse, collections, itertools, json


def ms(v):
    m = sum(v) / len(v)
    return m, (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1) / len(v)) ** 0.5


def load_run(path):
    acc, tok, n_att, kinds, ptok, first = {}, {}, [], collections.Counter(), [], {}
    for l in open(path):
        r = json.loads(l)
        acc[r["id"]] = float(r["final"]["correct"]); tok[r["id"]] = sum(x["tokens"] for x in r["attempts"])
        first[r["id"]] = float(r["attempts"][0]["correct"])
        n_att.append(len(r["attempts"])); ptok.append(sum(x["prompt_tokens"] for x in r["attempts"]))
        for x in r["attempts"]:
            if x["fb_kind"]: kinds[x["fb_kind"]] += 1
    return {"acc": acc, "tok": tok, "attempts": ms(n_att)[0], "kinds": dict(kinds), "prompt": ms(ptok)[0], "first": ms(list(first.values()))[0]}


def load_plain(path):
    d = json.load(open(path)); ife = d["summary"].get("set") == "ifeval" or d.get("set") == "ifeval"
    fin = lambda s: (not s["cut"]) and (s["pred"] is not None)

    def agree(order):
        used, seen = 0, []
        for s in order:
            used += s["tokens"]
            if ife:
                if s["correct"]: return True, used
            elif fin(s):
                if any(t["pred"] == s["pred"] for t in seen): return s["correct"], used
                seen.append(s)
        return (False if ife else (seen[0]["correct"] if seen else False)), used
    acc, tok = {}, {}
    for p in d["per_problem"]:
        r = [agree(o) for o in itertools.permutations(p["samples"])]
        acc[p["id"]] = sum(x for x, _ in r) / len(r); tok[p["id"]] = sum(t for _, t in r) / len(r)
    return {"acc": acc, "tok": tok}


def pair(a, b, la, lb):
    ids = [i for i in a["acc"] if i in b["acc"]]
    m, se = ms([a["acc"][i] - b["acc"][i] for i in ids]); tm, tse = ms([a["tok"][i] - b["tok"][i] for i in ids])
    print(f"   {la} minus {lb} (n={len(ids)}): accuracy {100 * m:+.1f} (SE {100 * se:.1f}), generated tokens {tm:+.0f} (SE {tse:.0f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--plain", default=""); ap.add_argument("--pairs", action="store_true")
    a = ap.parse_args()
    R = {p.split("/")[-1].replace(".jsonl", ""): load_run(p) for p in a.runs}
    plain = load_plain(a.plain) if a.plain else None
    if plain:
        ids = list(next(iter(R.values()))["acc"]); ids = [i for i in ids if i in plain["acc"]]
        m, se = ms([plain["acc"][i] for i in ids]); print(f"plain harness (n={len(ids)}): {100 * m:.1f}% (SE {100 * se:.1f}), {ms([plain['tok'][i] for i in ids])[0]:.0f} generated tokens per answer")
    for n, r in R.items():
        m, se = ms(list(r["acc"].values()))
        print(f"{n} (n={len(r['acc'])}): {100 * m:.1f}% (SE {100 * se:.1f}), {ms(list(r['tok'].values()))[0]:.0f} generated tokens per answer, "
              f"{r['prompt']:.0f} prompt tokens, {r['attempts']:.2f} attempts, first attempt {100 * r['first']:.1f}%, feedback sent: {r['kinds']}")
        if plain: pair(r, plain, n, "plain")
    if a.pairs:
        for (na, ra), (nb, rb) in itertools.combinations(R.items(), 2): pair(ra, rb, na, nb)
