#!/bin/bash
# Hu et al. column-507 edit, rebuilt by make_hu507.py: screening, thinking off, then all 500 problems
export PATH=/root/vllm-env/bin:$PATH
cd /workspace/wsp
while [ ! -f logs/EXTRA_DONE ]; do sleep 30; done
run() { name=$1; shift; [ -f qwen_results/$name.json ] && return; python qwen_eval.py --out qwen_results --name $name "$@" > logs/$name.log 2>&1; grep "^RESULT" logs/$name.log >> logs/summary.log || echo "FAILED $name" >> logs/summary.log; }
run hu507_think   --ckpt models/hu507 --thinking 1
run hu507_nothink --ckpt models/hu507 --thinking 0 --max-tokens 8192
run full_hu507_think --ckpt models/hu507 --thinking 1 --every 1
touch logs/HU_DONE
