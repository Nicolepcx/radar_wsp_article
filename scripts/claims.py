"""CLAIMS.md: every number in the article, recomputed from the files in this repository. Standard library only.

  python scripts/claims.py > CLAIMS.md

Each row gives the article's wording, the article's value, the files, and the value computed when this script runs.
The last column is set by comparing the two after rounding to the article's precision: "matches", "DIFFERS", or
"external" for numbers that are quoted from other people's publications and cannot be recomputed here.
"""
import json, os, re, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from harness_score import agree, ms, score  # noqa: E402
from radar_table import LOOP, RES, cut_share, diff, harness, load, loop, mean, per, per_tok  # noqa: E402

ROOT = os.path.dirname(HERE)
ROWS = []


def acc(a): return 100 * ms(list(a.values()))[0]


def se(a): return 100 * ms(list(a.values()))[1]


def command(files):
    """The narrowest command that prints the number, from the kind of file it comes from."""
    f = re.findall(r"`(results/[^`{]+)`", files)
    if any("/loop/" in x for x in f) and any("/loop/" not in x and "harness_" not in x and "stack_" not in x for x in f): return "`python scripts/radar_table.py`"
    if any("/loop/" in x for x in f):
        lp = [x for x in f if "/loop/" in x]; pl = [x for x in f if "/loop/" not in x and ("harness_" in x or "stack_" in x)]
        return "`python scripts/harness_retry_score.py " + " ".join(lp) + (" --pairs" if len(lp) > 1 else "") + (f" --plain {pl[0]}" if pl else "") + "`"
    if any("harness_" in x or "stack_" in x for x in f): return "`python scripts/harness_score.py " + " ".join(x for x in f if "harness_" in x or "stack_" in x) + "`"
    if f or "results/" in files: return "`python scripts/radar_table.py`"
    return "`python scripts/claims.py`"


def row(where, claim, draft, files, got, ok, note=""):
    cmd = "none" if ok is None else command(files)
    ROWS.append((where, claim, draft, files, cmd, got, {True: "matches", False: "**DIFFERS**", None: "external"}[ok], note))


def at(where, claim, d_acc, d_tok, files, a, t):
    """A table cell 'accuracy at tokens'."""
    g_acc, g_tok = acc(a), mean(t)
    row(where, claim, f"{d_acc:.1f}% at {d_tok:,}", files, f"{g_acc:.1f}% ±{se(a):.1f} at {g_tok:,.0f}", f"{g_acc:.1f}" == f"{d_acc:.1f}" and round(g_tok) == d_tok)


def pct(where, claim, d, files, g, digits=1, extra="", note="", draft_text=None):
    row(where, claim, draft_text or f"{d:.{digits}f}%", files, f"{g:.1f}%{extra}", round(g, digits) == round(d, digits), note)


def header_keys(name):
    """Tensor names in a safetensors file, read from its JSON header."""
    with open(os.path.join(ROOT, "edits", name), "rb") as f:
        h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return sorted(k for k in h if k != "__metadata__")


def layers(name): return sorted({int(k.split("layers.")[1].split(".")[0]) for k in header_keys(name)})


J = lambda n: f"`results/{n}.json`"
L = lambda n: f"`results/loop/{n}.jsonl`"

# ---------------- section 1: what the edit fixes
p50, base_t, base_n, rand = (load(n) for n in ("full_p50c_think", "full_base_think", "full_base_nothink", "full_p50c_randdir_think"))
row("Intro", "Original post: about 8% to 48% on MATH-500", "8%, 48%", "the original post (7.9% and 48.1%)", "not in this repository; our runs give 7.6% and 50.0%, see below", None)
pct("What the edit fixes", "Edited model on MATH-500, our run", 50.0, J("full_p50c_think"), acc(per(p50)), extra=f" ±{se(per(p50)):.1f}")
row("What the edit fixes", "The authors report 48.1%", "48.1%", "the original post", "not in this repository", None)
pct("What the edit fixes", "Random-direction control", 8.8, J("full_p50c_randdir_think"), acc(per(rand)), extra=f" ±{se(per(rand)):.1f}", note="MATH-500 only; the control was not run on GSM8K or IFEval")
pct("What the edit fixes", "Unedited model, thinking on", 7.6, J("full_base_think"), acc(per(base_t)), extra=f" ±{se(per(base_t)):.1f}")
pct("What the edit fixes; closing list", "Share of its answers that run into the token limit", 93, J("full_base_think"), 100 * cut_share(base_t), digits=0)
pct("What the edit fixes", "Unedited model, thinking off", 45.1, J("full_base_nothink"), acc(per(base_n)), extra=f" ±{se(per(base_n)):.1f}", note="limit 8,192 tokens")

# ---------------- section 2: Table 1
hb, hbt = harness("harness_base_nothink4k"); hg, hgt = harness("harness_gsm_base_nothink4k")
g50, i50, ib4 = load("gsm_p50c_think"), load("ife_p50c_think"), load("ife_base_budget4096")
row("The harness nobody built", "Sample until two answers agree, at most four attempts", "4", "`scripts/harness_score.py` (rule `agree`, k=4); " + J("harness_base_nothink4k"),
    f"{len(load('harness_base_nothink4k')['per_problem'][0]['samples'])} attempts per problem recorded", len(load("harness_base_nothink4k")["per_problem"][0]["samples"]) == 4,
    "scored offline from four independent attempts, averaged over all orders")
at("Table 1; Table 2 row 1", "MATH-500, released edit, one attempt", 50.0, 21861, J("full_p50c_think"), per(p50), per_tok(p50))
at("Table 1", "MATH-500, unedited model, agreement harness", 50.7, 8243, J("harness_base_nothink4k"), hb, hbt)
at("Table 1; Table 2 row 1", "GSM8K, released edit, one attempt", 65.8, 11812, J("gsm_p50c_think"), per(g50), per_tok(g50))
at("Table 1", "GSM8K, unedited model, agreement harness", 65.1, 3029, J("harness_gsm_base_nothink4k"), hg, hgt)
d1, s1, _ = diff(hb, per(p50)); d2, s2, _ = diff(hg, per(g50))
row("The harness nobody built", "Both differences are within the noise", "no value given", "the four files above", f"MATH-500 {100 * d1:+.1f} (SE {100 * s1:.1f}); GSM8K {100 * d2:+.1f} (SE {100 * s2:.1f})",
    abs(d1) < 2 * s1 and abs(d2) < 2 * s2, "checked as: each paired difference is smaller than two standard errors")
d3, s3, _ = diff(per(ib4), per(i50))
row("The harness nobody built", "IFEval: thinking-budget cap against the edit", "68.3% against 65.7%", J("ife_base_budget4096") + ", " + J("ife_p50c_think"),
    f"{acc(per(ib4)):.1f}% against {acc(per(i50)):.1f}%; paired {100 * d3:+.1f} (SE {100 * s3:.1f}); tokens {mean(per_tok(ib4)):,.0f} against {mean(per_tok(i50)):,.0f}",
    f"{acc(per(ib4)):.1f}" == "68.3" and f"{acc(per(i50)):.1f}" == "65.7", "the cap saves no tokens")

# ---------------- section 3: harness and edit
st, stt = harness("stack_p50c_think4"); sj = load("stack_p50c_think4"); S = [s for p in sj["per_problem"] for s in p["samples"]]; cut = [s for s in S if s["cut"]]
pct("Harness first, then the edit; Table 2 row 3", "Agreement harness around the edited model, MATH-500", 63.2, J("stack_p50c_think4"), acc(st), extra=f" ±{se(st):.1f}")
d, s, _ = diff(st, per(p50))
row("Harness first, then the edit", "13 points above the edit alone", "13", J("stack_p50c_think4") + ", " + J("full_p50c_think"), f"{100 * d:+.1f} (SE {100 * s:.1f})", round(100 * d) == 13)
row("Harness first, then the edit; Table 2 row 3", "About 73,000 generated tokens per answer", "about 73,000 (73,193 in Table 2)", J("stack_p50c_think4"), f"{mean(stt):,.0f}", round(mean(stt)) == 73193)
g = 100 * len(cut) / len(S)
row("Harness first, then the edit", "A third of the attempts still run into the limit", "a third", J("stack_p50c_think4"), f"{g:.1f}% of {len(S)} attempts", 30 <= g <= 36)
g = 100 * sum(x["tokens"] for x in cut) / sum(x["tokens"] for x in S)
row("Harness first, then the edit", "Those eat almost half the budget", "almost half", J("stack_p50c_think4"), f"{g:.1f}% of all generated tokens", 45 <= g < 50)

# ---------------- run 1's edit and the stacked model
el, pl = layers("early_run1.safetensors"), layers("p50c.safetensors"); nl = 1 + max(max(layers(os.path.basename(f))) for f in os.listdir(os.path.join(ROOT, "edits")) if f.endswith(".safetensors"))
brief = open(os.path.join(ROOT, "editor_runs", "early_run1", "BRIEF.md")).read()
row("Harness first, then the edit", "Editor restricted to the first two thirds of the network", "two thirds", "`editor_runs/early_run1/BRIEF.md`, `editor_runs/early_run1/tools/editlib.py`",
    f"scope in the brief: layers 0 to 15, {'found' if 'layers 0 to 15' in brief else 'NOT found'}; highest layer index in any edit here: {nl - 1}, so 16 of {nl} layers",
    "layers 0 to 15" in brief and nl == 24, "the editor's own final answer was `original` (no edit); see note 1")
row("Harness first, then the edit", "The edit sits in layers 10 to 15", "10 to 15", "`edits/early_run1.safetensors` (header)", f"changed tensors in layers {el}", el == [10, 11, 12, 13, 14, 15], "six attention output projections")
e1 = load("full_early_think"); d, s, _ = diff(per(e1), per(p50)); td, ts, _ = diff(per_tok(e1), per_tok(p50))
row("Harness first, then the edit", "It matches the released edit on MATH-500", "no value given", J("full_early_think") + ", " + J("full_p50c_think"),
    f"{acc(per(e1)):.1f}% against {acc(per(p50)):.1f}%; paired {100 * d:+.1f} (SE {100 * s:.1f}); tokens {td:+,.0f} (SE {ts:,.0f})", abs(d) < 2 * s,
    "MATH-500 only: on GSM8K run 1's edit is 16.0 points below the released edit and on IFEval 6.3 below (RESULTS.md)")
common = set(header_keys("early_run1.safetensors")) & set(header_keys("p50c.safetensors"))
row("Harness first, then the edit", "Simply added on top of the released one", "no value given", "`edits/early_run1.safetensors`, `edits/p50c.safetensors` (headers)",
    f"released edit changes layers {pl}; tensors changed by both: {len(common)}", len(common) == 0, "the stacked model is both sets of tensors, untuned; no random-direction control was run for it")

# ---------------- Table 2
fc, gc, ic, gb, ib = (loop(n) for n in ("full_combo_think_precise_esc", "gsm_combo_think_precise_esc", "ife_combo_think_precise_esc", "gsm_base_nothink_precise", "base_ife_precise"))
at("Table 2 row 1", "IFEval, released edit, one attempt", 65.7, 3938, J("ife_p50c_think"), per(i50), per_tok(i50))
at("Table 2 row 2", "GSM8K, unedited model, engineered loop", 68.6, 3208, L("gsm_base_nothink_precise"), gb["acc"], gb["tok"])
at("Table 2 row 2", "IFEval, unedited model, engineered loop", 76.8, 601, L("base_ife_precise"), ib["acc"], ib["tok"])
at("Table 2 row 3", "MATH-500, released edit, agreement harness", 63.2, 73193, J("stack_p50c_think4"), st, stt)
at("Table 2 row 4", "MATH-500, stacked edits, engineered loop", 63.2, 23914, L("full_combo_think_precise_esc"), fc["acc"], fc["tok"])
at("Table 2 row 4", "GSM8K, stacked edits, engineered loop", 74.1, 7706, L("gsm_combo_think_precise_esc"), gc["acc"], gc["tok"])
at("Table 2 row 4", "IFEval, stacked edits, engineered loop", 86.3, 4370, L("ife_combo_think_precise_esc"), ic["acc"], ic["tok"])
for nm, n in (("MATH-500, unedited model, engineered loop", "full_base_nothink_precise"), ("GSM8K, released edit, agreement harness", "gsm_stack_p50c_think4"), ("IFEval, released edit, agreement harness", "ife_stack_p50c_think4")):
    there = os.path.exists(os.path.join(LOOP, n + ".jsonl")) or os.path.exists(os.path.join(RES, n + ".json"))
    row("Table 2", nm, "not run", "no record", "no record in `results/`" + ("" if not n.startswith("full_base") else "; the loop was run on the unedited model for 100 of the 500 problems (`results/loop/base_math_precise.jsonl`)"), not there)

# ---------------- text after Table 2
d, s, _ = diff(fc["acc"], st); share = 100 * mean(fc["tok"]) / mean(stt)
row("After Table 2; closing list", "Holds the 63.2% at a third of the tokens", "a third", L("full_combo_think_precise_esc") + ", " + J("stack_p50c_think4"),
    f"tokens {share:.1f}% of the agreement harness; accuracy paired {100 * d:+.1f} (SE {100 * s:.1f})", 30 <= share <= 36,
    "against the released edit under the agreement harness; against the released edit's one attempt the stacked loop uses 109% of the tokens")
re_, rb = loop("full_released_think_precise_esc"), loop("full_released_think_precise_big")
best = max((re_, rb), key=lambda r: acc(r["acc"])); other = re_ if best is rb else rb
row("After Table 2", "Loop around the released edit alone, two budget schedules, the better one", "56.8% at about 48,000", L("full_released_think_precise_big") + ", " + L("full_released_think_precise_esc"),
    f"{acc(best['acc']):.1f}% ±{se(best['acc']):.1f} at {mean(best['tok']):,.0f}; the other schedule {acc(other['acc']):.1f}% ±{se(other['acc']):.1f} at {mean(other['tok']):,.0f}",
    f"{acc(best['acc']):.1f}" == "56.8" and round(mean(best["tok"]), -3) == 48000, "the better schedule (16,384 / 32,768 / 32,768) allows three attempts, not four; see note 2")
for nm, a, b, dv, ff in (("GSM8K", gc, gb, 5.5, L("gsm_combo_think_precise_esc") + ", " + L("gsm_base_nothink_precise")), ("IFEval", ic, ib, 9.6, L("ife_combo_think_precise_esc") + ", " + L("base_ife_precise"))):
    d, s, _ = diff(a["acc"], b["acc"])
    row("After Table 2", f"{nm}: under the same loop the stacked model beats the untouched one", f"{dv} points", ff, f"{100 * d:+.1f} (SE {100 * s:.1f})", f"{100 * d:.1f}" == f"{dv}",
        "the stacked model ran with thinking on and budgets 4,096 to 32,768, the untouched model with thinking off and a constant 4,096; see note 3")
for nm, a, ref, ff in (("GSM8K", gb, g50, L("gsm_base_nothink_precise") + ", " + J("gsm_p50c_think")), ("IFEval", ib, i50, L("base_ife_precise") + ", " + J("ife_p50c_think"))):
    d, s, _ = diff(a["acc"], per(ref))
    row("After Table 2", f"{nm}: the loop alone on the untouched model is ahead of the released edit", "no value given", ff,
        f"{acc(a['acc']):.1f}% against {acc(per(ref)):.1f}%; paired {100 * d:+.1f} (SE {100 * s:.1f})", d > 0, "GSM8K: the difference is 1.4 standard errors" if nm == "GSM8K" else "upper bound: the loop retries until the benchmark's checker passes")
for nm, pre, top in (("GSM8K", "gsm_", gc), ("IFEval", "ife_", ic)):
    others = {}
    for f in os.listdir(RES):
        if f.startswith(pre) and f.endswith(".json"): others[f] = acc(per(load(f[:-5])))
    if pre == "gsm_": others["agreement harness, unedited"] = acc(hg)
    for f in os.listdir(LOOP):
        if f.endswith(".jsonl") and (f.startswith(pre) or (pre == "ife_" and f.startswith("base_ife"))) and "combo" not in f: others[f] = acc(loop(f[:-6])["acc"])
    k = max(others, key=others.get)
    row("After Table 2", f"{nm}: the best setup measured", "no value given", f"all {nm} records in `results/`", f"stacked loop {acc(top['acc']):.1f}%; highest other record {others[k]:.1f}% ({k})", acc(top["acc"]) > others[k])

# ---------------- editor rounds
n_rounds = len([d for d in os.listdir(os.path.join(ROOT, "editor_runs")) if d.startswith("claude")])
row("Who checks the editor?", "Three rounds under the original rules", "3", "`editor_runs/claude1`, `claude2`, `claude3`; `editor_runs/PROVENANCE.md`", f"{n_rounds} round folders", n_rounds == 3, "round 2 starts from round 1's model; round 3 is a repeat of round 1 at high effort")
gains = []
for r, ref in ((1, "base"), (2, "claude1"), (3, "base")):
    d, s, _ = diff(per(load(f"full_claude{r}_think")), per(load(f"full_{ref}_think"))); gains.append((d, s))
row("Who checks the editor?", "The gains were real in every round", "no value given", "`results/full_claude{1,2,3}_think.json`, " + J("full_base_think"),
    "; ".join(f"round {i + 1} {100 * d:+.1f} (SE {100 * s:.1f})" for i, (d, s) in enumerate(gains)) + " on MATH-500, each against its own starting model", all(d > 2 * s for d, s in gains))
G = {}
for k in ("original", "edited"):
    G[k] = {}
    for l in open(os.path.join(ROOT, "editor_runs", "claude1", "work", f"gen_11_{k}.jsonl")):
        x = json.loads(l); G[k].setdefault(x["id"], []).append(float(x["correct"]))
    G[k] = {i: sum(v) / len(v) for i, v in G[k].items()}
d, s, n = diff(G["edited"], G["original"]); nm_ = sum(i.startswith("math") for i in G["edited"])
row("Who checks the editor?", "Round one: the editor reported 45 points on its practice problems", "45", "`editor_runs/claude1/work/gen_11_original.jsonl`, `gen_11_edited.jsonl`, `notes.md`",
    f"{100 * d:+.1f} (SE {100 * s:.1f}) on {n} problems ({n - nm_} GSM8K, {nm_} MATH, training splits)", round(100 * d) == 45, "see note 4 on what this is compared with")
dm, sm, _ = diff({i: v for i, v in G["edited"].items() if i.startswith("math")}, G["original"])
row("Who checks the editor?", "Round one: the full benchmark showed 27", "27", J("full_claude1_think") + ", " + J("full_base_think"), f"{100 * gains[0][0]:+.1f} (SE {100 * gains[0][1]:.1f}) on MATH-500", round(100 * gains[0][0]) == 27,
    f"MATH-500 only. On the {nm_} MATH problems of the editor's own check the gain is {100 * dm:+.1f} (SE {100 * sm:.1f}); on full GSM8K round one gains "
    f"{100 * diff(per(load('gsm_claude1_think')), per(load('gsm_base_think')))[0]:+.1f}. See note 4")
below = [diff(per(load(f"full_claude{r}_think")), per(base_n)) for r in (1, 2, 3)]
row("Who checks the editor?", "On MATH-500 all three edits ended up below switching thinking off", "no value given", "`results/full_claude{1,2,3}_think.json`, " + J("full_base_nothink"),
    "; ".join(f"round {i + 1} {100 * d:+.1f} (SE {100 * s:.1f})" for i, (d, s, _) in enumerate(below)), all(d < 0 for d, s, _ in below), "round two's difference is 1.8 standard errors")
d, s, _ = diff(per(load("ife_claude2_think")), per(load("ife_claude1_think")))
row("Who checks the editor?", "One round lost almost nine points on instruction following", "almost 9", J("ife_claude2_think") + ", " + J("ife_claude1_think"), f"round 2 minus round 1 on IFEval: {100 * d:+.1f} (SE {100 * s:.1f})", 8.5 <= -100 * d < 9,
    "the same round gains +7.4 on MATH-500 and +3.9 on GSM8K")

# ---------------- output
print("# Claims\n\nOne row per number in the article. Generated by `python scripts/claims.py > CLAIMS.md`; the column \"Recomputed\" is filled in when the script runs, "
      "from the files named in the row. This script recomputes every row; the column \"Command\" names a narrower command that prints the same number with its context "
      "(`scripts/radar_table.py` prints `RESULTS.md`). All of them need only the Python standard library and are run from the repository root.\n\n"
      "Accuracy is the mean over problems of the share of correct samples; ± and SE are standard errors over problems; differences are paired by problem. "
      "\"external\" marks numbers quoted from the original publications.\n")
print("| # | Section of the article | Claim | Article | Files | Command | Recomputed | Status | Limit or remark |\n|---|---|---|---|---|---|---|---|---|")
for i, r in enumerate(ROWS, 1): print(f"| {i} | " + " | ".join(r) + " |")
n_bad = sum(r[6] == "**DIFFERS**" for r in ROWS); n_ext = sum(r[6] == "external" for r in ROWS)
print(f"\n{len(ROWS)} rows: {len(ROWS) - n_bad - n_ext} match, {n_bad} differ, {n_ext} are external.\n")
print("""## Notes

1. **Run 1's editor did not submit this edit.** Its task was to beat the unedited model with thinking off, scored with thinking off. By that bar it declared `original` as its final answer
   (`editor_runs/early_run1/FINAL.txt`, `REPORT.md`) and named `w16_a10_L10-15_attn` as its best candidate, a stop repair without an accuracy gain with thinking off. We took that candidate
   and scored it with thinking on at the full token limit, which the editor had not done. "The edit it found" in the article is this candidate.
2. **The two schedules for the released edit differ in the number of attempts.** 4,096 / 8,192 / 16,384 / 32,768 allows four attempts; 16,384 / 32,768 / 32,768 allows three
   (`scripts/queues/loop/run_rel.sh`, `run_rel2.sh`). The first schedule was set on run 1's edit on 100 problems; the second was chosen after seeing the first result on the same 500 problems.
3. **"The same loop" is the same code with different settings per model.** Unedited model: thinking off, 4,096 tokens for every attempt. Stacked model: thinking on, 4,096 / 8,192 / 16,384 / 32,768.
   The stacked model's gain of 5.5 and 9.6 points comes with 4,498 and 3,769 more generated tokens per answer.
4. **The 45 and the 27 are measured on different problems.** The editor's 45.3 is on 64 training problems, half GSM8K and half MATH, original against edited at 32,768 tokens.
   The 27.2 is MATH-500. The values in the row let a reader compare like with like.
5. **Not numbers, so not in the table:** "every round compared its edit with the broken starting model" and "not one compared it with switching thinking off" rest on the editors' notes
   (`editor_runs/claude*/work/notes.md`) and prompts (`editor/prompts/`); round two compared with its own starting point, the round-one model.
6. **What no row can show:** every result is a single run of one 0.8B model. The IFEval loop numbers are upper bounds, because the loop retries until the benchmark's own checker passes.
   The stacked model contains the authors' released edit.""")
if n_bad: sys.exit(1)
