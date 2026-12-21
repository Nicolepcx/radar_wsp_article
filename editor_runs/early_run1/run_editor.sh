#!/bin/bash
cd /workspace/edit
export PATH=/root/.local/bin:$PATH BASH_DEFAULT_TIMEOUT_MS=1800000 BASH_MAX_TIMEOUT_MS=3600000
date +%s > .start
timeout 185m claude -p "$(cat BRIEF.md)" --model claude-fable-5-2 --effort high --permission-mode dontAsk \
  --allowedTools "Bash,Read,Write,Edit,Glob,Grep" --output-format stream-json --verbose < /dev/null > transcript.jsonl 2> claude.err
echo "EDITOR_EXIT $?" > EDITOR_DONE
