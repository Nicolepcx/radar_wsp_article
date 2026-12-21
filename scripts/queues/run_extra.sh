#!/bin/bash
# stronger repetition penalties, 100-problem screening, after the GSM8K queue
export PATH=/root/vllm-env/bin:$PATH
cd /workspace/wsp
while [ ! -f logs/GSM_DONE ]; do sleep 30; done
run() { name=$1; shift; [ -f qwen_results/$name.json ] && return; python qwen_eval.py --out qwen_results --name $name "$@" > logs/$name.log 2>&1; grep "^RESULT" logs/$name.log >> logs/summary.log || echo "FAILED $name" >> logs/summary.log; }
run base_think_reppen12 --ckpt models/Qwen3.5-0.8B --thinking 1 --sampling "{\"repetition_penalty\": 1.2}"
run base_think_reppen13 --ckpt models/Qwen3.5-0.8B --thinking 1 --sampling "{\"repetition_penalty\": 1.3}"
touch logs/EXTRA_DONE
