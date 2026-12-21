#!/bin/bash
cd /workspace/wsp; source /root/vllm-env/bin/activate
run(){ n=$1; shift; [ -f qwen_results/$n.json ] && return; python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.3 "$@" > logs/$n.log 2>&1; grep "^RESULT" logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; }
IFE="--set ifeval --split test --every 1"
run ife_claude2_nothink --ckpt models/claude2 $IFE --thinking 0 --max-tokens 8192
run ife_claude2_think   --ckpt models/claude2 $IFE --thinking 1
touch logs/P2B_DONE
