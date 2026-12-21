#!/bin/bash
# full MATH-500 (all 500 problems x 2 samples) for the configurations that decide the comparison
export PATH=/root/vllm-env/bin:$PATH
cd /workspace/wsp
while [ ! -f logs/CTRL_DONE ]; do sleep 30; done
run() { name=$1; shift; [ -f qwen_results/$name.json ] && return; python qwen_eval.py --out qwen_results --name $name --every 1 "$@" > logs/$name.log 2>&1; grep "^RESULT" logs/$name.log >> logs/summary.log || echo "FAILED $name" >> logs/summary.log; }
run full_base_nothink --ckpt models/Qwen3.5-0.8B --thinking 0 --max-tokens 8192
run full_p50c_nothink --ckpt models/p50c --thinking 0 --max-tokens 8192
run full_p50c_think   --ckpt models/p50c --thinking 1
run full_p50c_randdir_think --ckpt models/p50c_randdir --thinking 1
touch logs/FULL_DONE
