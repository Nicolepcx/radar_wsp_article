#!/bin/bash
cd /workspace/wsp; source /root/vllm-env/bin/activate
run(){ n=$1; shift; [ -f qwen_results/$n.json ] && return; flock gpu_slot.lock python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.36 --ckpt models/claude1 "$@" > logs/$n.log 2>&1; grep RESULT logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; }
run full_claude1_nothink --set math500 --every 1 --thinking 0 --max-tokens 8192
run full_claude1_think --set math500 --every 1 --thinking 1
run gsm_claude1_think --set gsm8k --every 3 --thinking 1
touch logs/CLAUDE1_DONE
