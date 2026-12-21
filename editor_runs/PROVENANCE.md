# Which model made the edits

Both editing rounds were run by the same model with the same settings.

| | Round one (`claude1`) | Round two (`claude2`) |
|---|---|---|
| Model | Claude Fable 5.2 (`claude-fable-5-2`) | Claude Fable 5.2 (`claude-fable-5-2`) |
| Reasoning effort | medium | medium |
| Thinking | adaptive | adaptive |
| Max output tokens per request | 128,000 | 128,000 |
| Client | Claude Code 2.1.325, general-purpose subagent | Claude Code 2.1.325, general-purpose subagent |
| Started (UTC) | 2026-11-15 23:37 | 2026-11-16 09:17 |
| Finished (UTC) | 2026-11-16 04:36 | 2026-11-16 13:41 |
| API requests | 136 | 166 |
| Tool calls | 103 | 153 |
| Starting weights | Qwen3.5-0.8B | the round-one model |
| Prompt | `editor/prompts/prompt_claude1.md` | `editor/prompts/prompt_claude2.md` |

These values are read from the agent transcripts (model id, effort and thinking mode as sent with every request).

Notes:
- The editor's only access to the model was the tool in `editor/editor.sh.template`; it had no gradients, no training and no web access.
- Round two was interrupted and resumed: its GPU machine was full for part of the run, so many generation requests failed at
  engine start (not charged against its ten-pass budget), and the run was moved to another machine. The agent rebuilt its
  candidate edit from its own notes after the move. One response in round two was blocked by an API content filter
  ("Output blocked by content filtering policy"); the agent was resumed afterwards and continued.
- One run per round. The result of an LLM editor is not deterministic; these two runs are single draws.

## Effort comparison run (`claude3`)

A repeat of round one at **high** reasoning effort: same starting weights (unedited Qwen3.5-0.8B), same prompt
(`editor/prompts/prompt_claude3.md` is the round-one prompt with the run name changed), same budgets, same tool versions.

| | Effort comparison (`claude3`) |
|---|---|
| Model | Claude Fable 5.2 (`claude-fable-5-2`) |
| Reasoning effort | high |
| Client | Claude Code, general-purpose subagent |
| Started (UTC) | 2026-11-16 18:58 |
| Finished (UTC) | 2026-11-16 23:38 |
| API requests | 163 |
| Tool calls | 163 |
| Budget used | 10 of 10 forward passes, 62 of 80 code runs |
| Edit | layer 16 `mlp.down_proj` column 998 set to zero; layer 22 `mlp.down_proj` column 573 doubled |

Model id and effort are read from the agent transcript, where they are recorded with every request. The edit was checked
against the original weights independently of the editor: two tensors differ, one column each, exact multiples 0 and 2.

Differences from round one that are not the effort setting:
- The GPU was not shared with other jobs during this run, so forward passes returned faster. The launch message said so
  where round one's said the GPU was shared.
- The editor's first generation request failed in activation capture after the generations had been written. The tool did
  not count it, and the editor used that file as its unedited baseline, so it had one uncounted generation pass.
- It is a second draw of a non-deterministic process, so a difference between the two runs cannot be attributed to effort alone.

The 1.6 GB activation dump of one forward pass (`work/fwd_3`) is not included.

## Early-layer run (`early_run1`)

A separate run with a different task, different tools and GPU access. It is not a fourth round under the release's rules.

| | Early-layer run (`early_run1`) |
|---|---|
| Model | Claude Fable 5.2 (`claude-fable-5-2`) |
| Reasoning effort | high |
| Client | Claude Code 2.1.327, started on the GPU machine by `early_run1/run_editor.sh` (`claude -p`, permission mode `dontAsk`, tools Bash, Read, Write, Edit, Glob, Grep) |
| Started (UTC) | 2026-11-18 10:42 |
| Duration | 122 minutes (limit in the brief: 150) |
| Assistant messages / tool calls | 125 / 63 |
| Scoring calls on edited models | 20 of 40 (the editor's count in its report; `early_run1/results/` holds the result files) |
| Starting weights | Qwen3.5-0.8B |
| Scope | tensors of layers 0 to 15, enforced by `early_run1/tools/editlib.py` |
| Brief | `early_run1/BRIEF.md` |
| Final answer | `original` (`early_run1/FINAL.txt`); best candidate `w16_a10_L10-15_attn`, published as `edits/early_run1.safetensors` |

Model id, client version, duration and message counts are read from the run's transcript; effort and tools from the launch script.

Notes:
- The editor had a GPU, could run forward and backward passes for attribution, and was forbidden to train. It was told to use only the four problem sets of its scoring tool and its evidence folder, and to have no internet access.
- Its task was scored with thinking off. The thinking-on scores of its candidate at the full token limit, which the article uses, are ours (`results/full_early_think.json` and the queues in `scripts/queues/early_edit/`).
- The editor's report names this candidate as the model to score for the stop repair, and as the best of its five direction-removal variants on its selection problems. We scored it and four of the editor's other models on 100 unseen problems (`early_run1/unseen/`, `scripts/queues/early_edit/unseen_queue.sh`) and then scored this candidate on the full sets.
- Not published: the evidence folder the brief refers to (a summary of our earlier results, a probe script with its outputs, 512 thinking-on answers of the unedited model), the transcript, the activation dumps in `work/` and the per-sample texts of the scoring calls. One sentence of the brief that names the probe script is replaced by a marked note.
- One run. The stacked model (this candidate plus the released edit) was not produced by the editor; we added the two sets of changed tensors.
