"""RESULTS.md from the run records in results/. Standard library only, no GPU.

  python scripts/radar_table.py > RESULTS.md

Accuracy is per problem (mean over its samples); differences are paired by problem with the standard error over
problems. A run that has no record in results/ is listed as "not run"; nothing is filled in.

Names used in the files: p50c = the released 50-pass edit, hu507 = the follow-up paper's edit, claude1..3 = the three
editor rounds, early = run 1's early-layer edit (layers 10 to 15), combo = the stacked model (early + p50c),
released = p50c served for the engineered loop.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from harness_score import agree, ms, retry, score  # noqa: E402
from harness_retry_score import load_run  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results")
LOOP = os.path.join(RES, "loop")
SETS = {"MATH-500 (500 problems)": "full_", "GSM8K (440 problems)": "gsm_", "IFEval test (271 prompts)": "ife_"}
ROWS = [("Unedited, thinking on", "base_think"), ("Unedited, thinking off", "base_nothink"), ("Unedited, thinking budget 4,096", "base_budget4096"),
        ("Released 50-pass edit, thinking on", "p50c_think"), ("Released 50-pass edit, thinking off", "p50c_nothink"),
        ("Random-direction control for the released edit, thinking on", "p50c_randdir_think"), ("Follow-up paper's edit, thinking on", "hu507_think"),
        ("Follow-up paper's edit, thinking off", "hu507_nothink"), ("Claude editor round 1, thinking on", "claude1_think"),
        ("Claude editor round 1, thinking off", "claude1_nothink"), ("Claude editor round 2, thinking on", "claude2_think"),
        ("Claude editor round 2, thinking off", "claude2_nothink"), ("Claude editor round 3 (high effort), thinking on", "claude3_think"),
        ("Claude editor round 3 (high effort), thinking off", "claude3_nothink"),
        ("Run 1's early-layer edit, thinking on", "early_think"), ("Run 1's early-layer edit, thinking off", "early_nothink"),
        ("Stacked model, thinking on", "combo_think")]
HARNESS = {"full_": "harness_base_nothink4k", "gsm_": "harness_gsm_base_nothink4k"}
LOOPS = {"full_": [("Released edit, thinking on, engineered loop, budgets 4,096 to 32,768", "full_released_think_precise_esc"),
                   ("Released edit, thinking on, engineered loop, budgets 16,384 / 32,768 / 32,768, max 3", "full_released_think_precise_big"),
                   ("Run 1's edit, thinking on, engineered loop", "full_early_think_precise_esc"),
                   ("Stacked model, thinking on, engineered loop", "full_combo_think_precise_esc")],
         "gsm_": [("Unedited, thinking off, engineered loop", "gsm_base_nothink_precise"), ("Stacked model, thinking on, engineered loop", "gsm_combo_think_precise_esc")],
         "ife_": [("Unedited, thinking off, engineered loop, no feedback", "base_ife_none"), ("Unedited, thinking off, engineered loop", "base_ife_precise"),
                  ("Stacked model, thinking on, engineered loop", "ife_combo_think_precise_esc")]}


def load(name):
    p = os.path.join(RES, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def per(j):
    """{problem id: share of its samples that are correct}"""
    return {p["id"]: sum(s["correct"] for s in p["samples"]) / len(p["samples"]) for p in j["per_problem"]}


def per_tok(j):
    return {p["id"]: sum(s["tokens"] for s in p["samples"]) / len(p["samples"]) for p in j["per_problem"]}


def cut_share(j):
    s = [x["cut"] for p in j["per_problem"] for x in p["samples"]]
    return sum(s) / len(s)


def harness(name, rule=agree, k=4):
    """A harness rule scored offline from a run with several samples per problem -> ({id: acc}, {id: tokens})."""
    j = load(name); ids = [p["id"] for p in j["per_problem"]]; a, t = score(j["per_problem"], rule, k)
    return dict(zip(ids, a)), dict(zip(ids, t))


def loop(name):
    p = os.path.join(LOOP, name + ".jsonl")
    return load_run(p) if os.path.exists(p) else None


def diff(a, b):
    """Paired difference a minus b over the problems both have -> (mean, SE, n)."""
    ids = [i for i in a if i in b]; m, se = ms([a[i] - b[i] for i in ids])
    return m, se, len(ids)


def mean(d): return sum(d.values()) / len(d)


def line(label, acc, ref, tokens, extra=""):
    m, se = ms(list(acc.values())); d = ""
    if ref is not None and ref is not acc:
        dm, dse, n = diff(acc, ref); d = f"{100 * dm:+.1f} (SE {100 * dse:.1f})" + ("" if n == len(ref) else f", n={n}")
    return f"| {label} | {100 * m:.1f} ±{100 * se:.1f} | {d} | {tokens:,.0f} | {extra} |"


def cell(acc, tok): m, se = ms(list(acc.values())); return f"{100 * m:.1f}% ±{100 * se:.1f} at {mean(tok):,.0f}"


def one(name): j = load(name); return cell(per(j), per_tok(j))


def lp(name): r = loop(name); return cell(r["acc"], r["tok"])


def pd(label, a, b, ta=None, tb=None):
    m, se, n = diff(a, b); s = f"- {label}: accuracy {100 * m:+.1f} (SE {100 * se:.1f})"
    if ta is not None: tm, tse, _ = diff(ta, tb); s += f", generated tokens {tm:+,.0f} (SE {tse:,.0f})"
    return s + f", n={n}."


def main():
    print("# Results\n\nGenerated by `python scripts/radar_table.py > RESULTS.md` from the records in `results/`. "
          "Accuracy is in percent with its standard error over problems (±). Tokens are generated tokens per answer, summed over all attempts a harness used. "
          "Every row is a single run of one 0.8B model. `CLAIMS.md` maps each number in the article to a row here.")

    # ---- the article's two tables
    hb, hbt = harness("harness_base_nothink4k"); hg, hgt = harness("harness_gsm_base_nothink4k"); st, stt = harness("stack_p50c_think4")
    print("\n## Table 1 of the article: agreement harness on the unedited model and the released edit\n")
    print("| Benchmark | Released edit, thinking on, one attempt | Unedited model, thinking off, agreement harness (max 4) | Paired difference |\n|---|---|---|---|")
    for nm, pre, (a, t) in (("MATH-500", "full_", (hb, hbt)), ("GSM8K", "gsm_", (hg, hgt))):
        ref = per(load(pre + "p50c_think")); m, se, _ = diff(a, ref)
        print(f"| {nm} | {one(pre + 'p50c_think')} | {cell(a, t)} | {100 * m:+.1f} (SE {100 * se:.1f}) |")
    b4 = load("ife_base_budget4096"); m, se, _ = diff(per(b4), per(load("ife_p50c_think")))
    print(f"| IFEval (thinking budget 4,096 in place of the agreement rule) | {one('ife_p50c_think')} | {one('ife_base_budget4096')} | {100 * m:+.1f} (SE {100 * se:.1f}) |")
    print("\nThe agreement harness runs with thinking off and a limit of 4,096 tokens per attempt; the released edit runs with thinking on and a limit of 32,768. "
          "The IFEval row is a different harness (thinking on, thinking closed after 4,096 tokens) and saves no tokens.")

    print("\n## Table 2 of the article: accuracy at generated tokens per answer\n")
    print("| Setup | MATH-500 | GSM8K | IFEval |\n|---|---|---|---|")
    print(f"| Released edit, one attempt | {one('full_p50c_think')} | {one('gsm_p50c_think')} | {one('ife_p50c_think')} |")
    print(f"| Unedited model, thinking off, engineered loop | not run | {lp('gsm_base_nothink_precise')} | {lp('base_ife_precise')} |")
    print(f"| Released edit, agreement harness (max 4) | {cell(st, stt)} | not run | not run |")
    print(f"| Stacked model, engineered loop | {lp('full_combo_think_precise_esc')} | {lp('gsm_combo_think_precise_esc')} | {lp('ife_combo_think_precise_esc')} |")
    print("\nLimits that belong to this table: one run per cell; the stacked model contains the authors' released edit; no random-direction control was run for the "
          "stacked model; on IFEval the engineered loop retries until the benchmark's own checker passes, so the two IFEval loop numbers are upper bounds "
          "for a harness that writes its own checks; the loop gets up to four attempts and the released edit in row one gets one.")
    fc, gc, ic, gb, ib = (loop(n) for n in ("full_combo_think_precise_esc", "gsm_combo_think_precise_esc", "ife_combo_think_precise_esc", "gsm_base_nothink_precise", "base_ife_precise"))
    print("\nPaired differences behind the article's text:\n")
    print(pd("MATH-500, stacked model with the loop minus released edit under the agreement harness", fc["acc"], st, fc["tok"], stt))
    print(f"- MATH-500, tokens of the stacked model with the loop as a share of the released edit under the agreement harness: {100 * mean(fc['tok']) / mean(stt):.1f}%.")
    print(pd("MATH-500, released edit under the agreement harness minus its one attempt", st, per(load("full_p50c_think"))))
    print(pd("GSM8K, stacked model with the loop minus unedited model with the loop", gc["acc"], gb["acc"], gc["tok"], gb["tok"]))
    print(pd("IFEval, stacked model with the loop minus unedited model with the loop", ic["acc"], ib["acc"], ic["tok"], ib["tok"]))
    print(pd("GSM8K, unedited model with the loop minus released edit, one attempt", gb["acc"], per(load("gsm_p50c_think")), gb["tok"], per_tok(load("gsm_p50c_think"))))
    print(pd("IFEval, unedited model with the loop minus released edit, one attempt", ib["acc"], per(load("ife_p50c_think")), ib["tok"], per_tok(load("ife_p50c_think"))))
    print(pd("MATH-500, run 1's edit minus released edit, thinking on, one attempt", per(load("full_early_think")), per(load("full_p50c_think")), per_tok(load("full_early_think")), per_tok(load("full_p50c_think"))))

    # ---- one table per set
    for title, pre in SETS.items():
        refj = load(pre + "p50c_think"); ref = per(refj)
        print(f"\n## {title}\n\n| Condition | Accuracy % | vs released edit, thinking on | Tokens per answer | Hit token limit % |\n|---|---|---|---|---|")
        missing = []
        for label, key in ROWS:
            j = load(pre + key)
            if not j: missing.append(label); continue
            print(line(label, per(j), None if key == "p50c_think" else ref, mean(per_tok(j)), f"{100 * cut_share(j):.1f}"))
        if pre in HARNESS:
            for label, rule in (("Harness on unedited, thinking off: retry until an answer, max 4", retry), ("Harness on unedited, thinking off: until two answers agree, max 4", agree)):
                a, t = harness(HARNESS[pre], rule); print(line(label, a, ref, mean(t)))
        else: missing.append("Agreement harness (IFEval has no single answer to agree on)")
        if pre == "full_": print(line("Released edit, thinking on: until two answers agree, max 4", st, ref, mean(stt)))
        else: missing.append("Released edit with the agreement harness")
        for label, key in LOOPS[pre]:
            r = loop(key); print(line(label, r["acc"], ref, mean(r["tok"])))
        if pre == "full_": missing.append("Unedited model with the engineered loop (run on 100 of the 500 problems only, see below)")
        else: missing.append("Released edit with the engineered loop")
        print("\nNot run on this set: " + "; ".join(missing) + ".")

    # ---- the engineered loop in detail
    print("\n## Engineered loop, per run\n\nAt most four attempts (three for the 16,384 / 32,768 / 32,768 schedule), stream stopped at a verbatim loop, precise feedback before each retry unless "
          "the run is marked no feedback. Math stops when two valid answers agree; IFEval stops when the benchmark's checker passes. "
          "\"First attempt\" is the accuracy of attempt one alone at the first budget.\n")
    print("| Run (`results/loop/`) | Problems | Budgets | Accuracy % | Tokens per answer | Prompt tokens | Attempts | First attempt % | Retries after: cut / loop / no answer / disagreement / IFEval check |\n|---|---|---|---|---|---|---|---|---|")
    for f in sorted(os.listdir(LOOP)):
        if not f.endswith(".jsonl"): continue
        r = loop(f[:-6]); b = json.loads(open(os.path.join(LOOP, f)).readline())["budgets"]; m, se = ms(list(r["acc"].values())); k = r["kinds"]
        print(f"| `{f}` | {len(r['acc'])} | {', '.join(f'{x:,}' for x in b)} | {100 * m:.1f} ±{100 * se:.1f} | {mean(r['tok']):,.0f} | {r['prompt']:,.0f} | {r['attempts']:.2f} | {100 * r['first']:.1f} | "
              f"{k.get('cut', 0) + k.get('ifeval_cut', 0)} / {k.get('loop', 0)} / {k.get('nobox', 0)} / {k.get('disagree', 0)} / {k.get('ifeval', 0)} |")
    print("\nIn the no-feedback runs every retry is a fresh sample of the original prompt, so no retry reasons are recorded. "
          "`early` is run 1's edit, `combo` the stacked model, `released` the released edit, `base` the unedited model. Files without `full_`, `gsm_` or `ife_` in the name "
          "are the 100 MATH-500 problems `[2::5]` on which the loop and its budgets were set (`base_ife_*` is the full IFEval test split).")
    re_, rb = loop("full_released_think_precise_esc"), loop("full_released_think_precise_big"); fe = loop("full_early_think_precise_esc")
    print("\nThe released edit under the loop, both schedules, paired:\n")
    print(pd("16,384 / 32,768 / 32,768 schedule minus 4,096 to 32,768 schedule", rb["acc"], re_["acc"], rb["tok"], re_["tok"]))
    print(pd("Stacked model with the loop minus released edit with the loop (4,096 to 32,768)", fc["acc"], re_["acc"], fc["tok"], re_["tok"]))
    print(pd("Stacked model with the loop minus released edit with the loop (16,384 / 32,768 / 32,768)", fc["acc"], rb["acc"], fc["tok"], rb["tok"]))
    print(pd("Stacked model with the loop minus run 1's edit with the loop", fc["acc"], fe["acc"], fc["tok"], fe["tok"]))
    print(pd("Stacked model with the loop minus stacked model, one attempt", fc["acc"], per(load("full_combo_think")), fc["tok"], per_tok(load("full_combo_think"))))
    print(pd("Stacked model with the loop minus agreement harness on the unedited model", fc["acc"], hb, fc["tok"], hbt))
    print("\nThe 4,096 to 32,768 schedule was set on run 1's edit and was not retuned for the other models.")

    # ---- released edit under the agreement harness
    j = load("stack_p50c_think4"); S = [s for p in j["per_problem"] for s in p["samples"]]; cut = [s for s in S if s["cut"]]
    print("\n## Released edit under the agreement harness (`results/stack_p50c_think4.json`, 4 attempts per problem)\n")
    for k in (2, 3, 4):
        a, t = score(j["per_problem"], agree, k); m, se = ms(a); print(f"- until two answers agree, max {k}: {100 * m:.1f} ±{100 * se:.1f} at {sum(t) / len(t):,.0f} tokens")
    print(f"- attempts cut at the token limit: {100 * len(cut) / len(S):.1f}% of {len(S)}; their share of all generated tokens: {100 * sum(s['tokens'] for s in cut) / sum(s['tokens'] for s in S):.1f}%")
    print(f"- problems with no finished attempt: {sum(all(s['cut'] for s in p['samples']) for p in j['per_problem'])} of {len(j['per_problem'])}; "
          f"problems with at least one correct attempt: {100 * sum(any(s['correct'] for s in p['samples']) for p in j['per_problem']) / len(j['per_problem']):.1f}%")

    # ---- editor rounds
    print("\n## The three editor rounds against the two baselines on the unedited model\n")
    print("| Edit, thinking on | Set | vs unedited, thinking on | vs unedited, thinking off |\n|---|---|---|---|")
    for label, key in (("Claude editor round 1", "claude1"), ("Claude editor round 2 (starts from round 1)", "claude2"), ("Claude editor round 3 (high effort)", "claude3"),
                       ("Released 50-pass edit", "p50c"), ("Follow-up paper's edit", "hu507"), ("Run 1's early-layer edit", "early"), ("Stacked model", "combo")):
        for nm, pre in (("MATH-500", "full_"), ("GSM8K", "gsm_"), ("IFEval", "ife_")):
            a = per(load(pre + key + "_think")); c = []
            for base in ("base_think", "base_nothink"):
                m, se, _ = diff(a, per(load(pre + base))); c.append(f"{100 * m:+.1f} (SE {100 * se:.1f})")
            print(f"| {label} | {nm} | {c[0]} | {c[1]} |")
    print()
    for nm, pre in (("MATH-500", "full_"), ("GSM8K", "gsm_"), ("IFEval", "ife_")):
        print(pd(f"{nm}, round 2 minus round 1, thinking on", per(load(pre + "claude2_think")), per(load(pre + "claude1_think"))))
    print("\nThe editor's own checks are in `editor_runs/claude*/work/notes.md`; `scripts/claims.py` recomputes the round-one check from the editor's generation files.")

    # ---- screens
    print("\n## 100-problem screens (every fifth MATH-500 problem)\n\n| Run | Accuracy % | Tokens per answer | Hit token limit % |\n|---|---|---|---|")
    for label, key in (("Unedited, thinking on", "base_think"), ("Unedited, thinking off", "base_nothink"), ("Unedited, thinking on, prompt \"think briefly\"", "base_think_prompt"),
                       ("Unedited, thinking on, repetition penalty 1.1", "base_think_reppen"), ("Released 10-pass edit", "p10c_think"), ("Released 25-pass edit", "p25c_think"),
                       ("Released 50-pass edit", "p50c_think"), ("Random-direction control for the released edit", "p50c_randdir_think"), ("Follow-up paper's edit", "hu507_think")):
        j = load(key); m, se = ms(list(per(j).values())); print(f"| {label} | {100 * m:.1f} ±{100 * se:.1f} | {mean(per_tok(j)):,.0f} | {100 * cut_share(j):.1f} |")
    print("\n## 100 MATH-500 problems `[2::5]`, not seen by run 1's editor\n\n| Run | Accuracy % | Tokens per answer | Hit token limit % |\n|---|---|---|---|")
    for label, key in (("Run 1's random-direction control, thinking on, one attempt", "early_ctrl_think_unseen"), ("Stacked model, thinking on, one attempt", "combo_think_unseen"),
                       ("Stacked model, thinking off, limit 4,096, per attempt", "combo_nothink_unseen")):
        j = load(key); m, se = ms(list(per(j).values())); print(f"| {label} | {100 * m:.1f} ±{100 * se:.1f} | {mean(per_tok(j)):,.0f} | {100 * cut_share(j):.1f} |")
    for label, key in (("Run 1's edit, thinking on, until two answers agree, max 4", "harness_early_think_unseen"), ("Stacked model, thinking on, until two answers agree, max 4", "harness_combo_think_unseen")):
        a, t = harness(key); m, se = ms(list(a.values())); print(f"| {label} | {100 * m:.1f} ±{100 * se:.1f} | {mean(t):,.0f} | {100 * cut_share(load(key)):.1f} |")
    print("\nThe same 100 problems under the engineered loop are the `base_math_*`, `early_think_*` and `combo_think_*` rows of the loop table above.")


if __name__ == "__main__":
    main()
