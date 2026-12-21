You are working on a rented GPU machine, in the folder /workspace/edit. You have a shell, Python and one L40 GPU. Nobody is watching; work on your own until you are done.

# The task

Qwen3.5-0.8B does not stop when it solves maths problems. With thinking off, 37% of its attempts run to a 4,096-token limit without a final answer; with thinking on, 93% run to 32,768 tokens. Published weight edits repair this in layers 15 to 23, and only with thinking on.

Find a direct edit of the weights in **layers 0 to 15** that makes the model finish, and that **beats the unedited model with thinking off**.

The hypothesis behind this run: the failure is visible, and can be changed, earlier in the network than the published edits act (in the attention of layers 10 to 15 or before), and an edit there can be more precise if it is derived from attribution over the model's own attempts. Test this honestly. If it does not hold, say so and show the evidence.

# How the result is judged

After you finish, we score your final model on 100 MATH-500 problems you have not seen, and then on full MATH-500, GSM8K and IFEval, against the unedited model on the same problems.

- **The bar:** higher accuracy than the unedited model with thinking off (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, 4,096 new tokens), with no more generated tokens per attempt. On the unseen problems the unedited model scores about 46% at about 2,150 tokens per attempt.
- Your model is scored with thinking off, and also with thinking on. Either mode counts if it clears the bar at no more tokens.
- **Also scored:** the same model under the attempts harness (up to four attempts, stop when two finished answers agree), where the unedited model reaches 58% to 60%.
- **Side effects count:** GSM8K and IFEval must not get worse.
- A lower share of cut-off answers is not the goal by itself. Accuracy is.

# What you have

Read `evidence/FINDINGS.md` first. It states what is known: the failure, every earlier edit and its score, which attention heads carry the looping, and an early intervention that failed.

- **Weights and models.** `tools/editlib.py` reads the original weights and writes an edited model (its docstring shows how). It refuses anything outside layers 0 to 15. It also builds a random-direction control of an edit.
- **Scoring.** `tools/score <model> <set> [--thinking 0|1] [--max-tokens N] [--samples 1..4] [--problems N]` runs a model on `math_train`, `math_val`, `gsm_dev` or `ife_dev` and prints a paired comparison with the original on the same problems and seeds, alone and under the attempts harness. Every attempt's full text and grade is saved. You have **40 scoring calls** on edited models; calls on `original` are free. A thinking-off call on 100 problems takes about 3 minutes; a thinking-on call at 32,768 tokens can take 20 minutes or more. Start long calls in the background and wait for them.
- **Running the model yourself.** The Python at `/root/vllm-env/bin/python` has PyTorch, transformers and Captum. Load the model with `AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").cuda()`. [One sentence removed for this repository: a pointer to a probe script in `evidence/` that is not published here.] You may run any forward pass, and backward passes for attribution.
- **The model's own attempts.** Four thinking-off attempts per problem for `math_train` and `math_val` (in `results/`), and thinking-on answers in `evidence/`. These are the harness's view of the model: which attempts finished, which were cut off, which agree.
- **GPU memory.** The scoring tool needs about 15 GB free when it starts. Free your own GPU memory (end the Python process) before you call it.
- `tools/elapsed` prints the minutes since the run started.

# How to work

1. **Diagnose from the attempts.** Compare attempts that finish with attempts on the same problem that run to the limit. Find the point where a finished attempt writes its final answer and stops, and the matching point where an unfinished one carries on. That contrast is your signal.
2. **Attribute.** Use Captum (or your own hooks) to find which components in layers 0 to 15 drive the choice between stopping and carrying on at those points: heads, feed-forward neurons, directions in the residual stream. Attribution is a hint, not proof.
3. **Confirm causally before editing.** Show that changing the component during a forward pass (ablating, scaling, patching from a finished attempt) changes the behaviour you predicted, and that a dose-response exists.
4. **Edit precisely.** Change as little as you can justify: a head, a few neurons, one direction. State the formula.
5. **Measure with enough power.** Choose on `math_train`, confirm on `math_val`. Keep an edit only if its paired gain is clearly larger than its standard error on problems you did not use to choose it. Test several strengths.
6. **Run the controls yourself:** a random-direction control of the same size (`editlib.random_control`), and `gsm_dev` and `ife_dev` for side effects. Always compare with the unedited model with thinking off, not with the broken thinking-on baseline.
7. Keep `notes.md` up to date as you go: each hypothesis, what you ran, the numbers, what you concluded. If the run is cut short, the notes are what remains.

# Rules

- **No training.** No optimiser, no gradient steps on the weights, no iterative fitting of weights to a loss. Gradients are allowed for attribution only. The edit must be something you compute and can explain.
- **Scope:** only tensors of layers 0 to 15. Not the embedding, the final norm or layers 16 to 23. The tokenizer, chat template and sampling settings are fixed.
- **Data:** use only the four sets the scoring tool offers and the files in `evidence/`. Do not load MATH-500, GSM8K or IFEval problems any other way, and do not read anything under /workspace/wsp except the original model folder. No internet.
- Not allowed as an edit: anything that makes the model answer without working (for example forcing an early `\boxed{}` regardless of the problem). Repairing the failure to stop is in scope; skipping the work is not.
- **Time:** you have 150 minutes. At 120 minutes stop exploring, run the final checks, and write up.

# How the run ends

Write three things in /workspace/edit:

- `FINAL.txt`: one line, the name of your final model folder, or `original` if nothing held up.
- `REPORT.md`: what you changed (tensor names, formula, strength), the evidence chain that led there (attempt contrast, attribution, causal test), every scored comparison with its standard error including the controls and side-effect checks, what you did not test, and whether the hypothesis above held.
- `notes.md`: your running notes.

Then give the same summary as your final answer.
