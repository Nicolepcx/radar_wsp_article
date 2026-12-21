"""Score harness rules from k independent attempts per problem (a qwen_eval result with --samples k).
Each rule is averaged over all orderings of the attempts.   python harness_score.py <result.json> [more.json ...]
  retry k : take attempts in order until one finishes with an answer (not cut, answer extracted), at most k attempts
  agree k : take attempts in order until two finished attempts give the same answer, at most k attempts;
            without agreement, the first finished answer is used"""
import itertools, json, math, sys


def fin(s): return (not s["cut"]) and s["pred"] is not None


def retry(order, k):
    used = 0
    for s in order[:k]:
        used += s["tokens"]
        if fin(s): return s["correct"], used
    return False, used


def agree(order, k):
    used, seen = 0, []
    for s in order[:k]:
        used += s["tokens"]
        if fin(s):
            if any(t["pred"] == s["pred"] for t in seen): return s["correct"], used
            seen.append(s)
    return (seen[0]["correct"] if seen else False), used


def score(per, rule, k):
    acc, tok = [], []
    for p in per:
        r = [rule(o, k) for o in itertools.permutations(p["samples"])]
        acc.append(sum(a for a, _ in r) / len(r)); tok.append(sum(t for _, t in r) / len(r))
    return acc, tok


def ms(x):
    m = sum(x) / len(x); return m, math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


if __name__ == "__main__":
    for fn in sys.argv[1:]:
        per = json.load(open(fn))["per_problem"]; n = len(per[0]["samples"])
        print(f"{fn}: {len(per)} problems x {n} attempts; any correct {100 * sum(any(s['correct'] for s in p['samples']) for p in per) / len(per):.1f}%; cut {100 * sum(s['cut'] for p in per for s in p['samples']) / (n * len(per)):.1f}%")
        for name, rule, ks in (("retry", retry, range(1, n + 1)), ("agree", agree, range(2, n + 1))):
            for k in ks:
                a, t = score(per, rule, k); m, se = ms(a)
                print(f"  {name} max {k}: {100 * m:.1f} ±{100 * se:.1f} @ {sum(t) / len(t):,.0f} tokens")
