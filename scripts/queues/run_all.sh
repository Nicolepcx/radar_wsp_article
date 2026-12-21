#!/bin/bash
export PATH=/root/vllm-env/bin:$PATH
cd /workspace/wsp
run() { name=$1; shift; [ -f qwen_results/$name.json ] && return; python qwen_eval.py --out qwen_results --name $name "$@" > logs/$name.log 2>&1; grep "^RESULT" logs/$name.log >> logs/summary.log || echo "FAILED $name" >> logs/summary.log; }
run base_think   --ckpt models/Qwen3.5-0.8B --thinking 1
run p50c_think   --ckpt models/p50c --thinking 1
run p25c_think   --ckpt models/p25c --thinking 1
run p10c_think   --ckpt models/p10c --thinking 1
run p50c_nothink --ckpt models/p50c --thinking 0 --max-tokens 8192
run base_think_reppen --ckpt models/Qwen3.5-0.8B --thinking 1 --sampling "{\"repetition_penalty\": 1.1}"
run base_think_prompt --ckpt models/Qwen3.5-0.8B --thinking 1 --suffix "Think briefly: work through the problem once, do not re-check or repeat steps you have already done, then give the final answer."
touch logs/ALL_DONE
