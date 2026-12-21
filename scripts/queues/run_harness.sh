#!/bin/bash
cd /workspace/wsp
for c in base:models/Qwen3.5-0.8B p50c:models/p50c; do
  n=harness_${c%%:*}_nothink4k
  flock /workspace/wsp/gpu_slot.lock python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.36 --ckpt ${c#*:} --thinking 0 --every 1 --samples 4 --max-tokens 4096 > logs/$n.log 2>&1
  grep "^RESULT" logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log
done
touch logs/HARNESS_DONE
