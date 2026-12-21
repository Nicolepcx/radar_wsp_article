#!/bin/bash
# GSM8K test, every 3rd problem (440 problems x 2 samples), after the full MATH-500 queue
export PATH=/root/vllm-env/bin:$PATH
cd /workspace/wsp
while [ ! -f logs/FULL_DONE ]; do sleep 30; done
run() { name=$1; shift; [ -f qwen_results/$name.json ] && return; python qwen_eval.py --out qwen_results --name $name --set gsm8k --every 3 "$@" > logs/$name.log 2>&1; grep "^RESULT" logs/$name.log >> logs/summary.log || echo "FAILED $name" >> logs/summary.log; }
run gsm_base_nothink --ckpt models/Qwen3.5-0.8B --thinking 0 --max-tokens 8192
run gsm_p50c_nothink --ckpt models/p50c --thinking 0 --max-tokens 8192
run gsm_p50c_think   --ckpt models/p50c --thinking 1
run gsm_base_think   --ckpt models/Qwen3.5-0.8B --thinking 1
touch logs/GSM_DONE
