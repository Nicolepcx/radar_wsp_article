"""Shorten a harness_retry.py output so that it fits into the repository: every attempt keeps all its fields, but its
`text` is replaced by `text_head` (first 400 characters) and `text_tail` (last 1,600 characters) and `text_chars`.
  python scripts/slim_loop_output.py FULL.jsonl SLIM.jsonl
harness_retry_score.py does not read the text, so the scores of the full and the shortened file are the same."""
import json, sys

src, dst = sys.argv[1:3]
with open(dst, "w") as out:
    for line in open(src):
        r = json.loads(line)
        for a in r["attempts"]:
            t = a.pop("text"); a["text_chars"] = len(t); a["text_head"] = t[:400]; a["text_tail"] = t[-1600:] if len(t) > 400 else ""
        out.write(json.dumps(r) + "\n")
