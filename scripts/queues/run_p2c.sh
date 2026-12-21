#!/bin/bash
cd /workspace/wsp; source /root/vllm-env/bin/activate
run(){ n=$1; shift; [ -f qwen_results/$n.json ] && return; python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.3 "$@" > logs/$n.log 2>&1; grep "^RESULT" logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; }
G="--set gsm8k --every 3"
run gsm_claude1_nothink --ckpt models/claude1 $G --thinking 0 --max-tokens 8192
run gsm_claude2_nothink --ckpt models/claude2 $G --thinking 0 --max-tokens 8192
run gsm_hu507_nothink   --ckpt models/hu507   $G --thinking 0 --max-tokens 8192
run gsm_hu507_think     --ckpt models/hu507   $G --thinking 1
run full_base_think     --ckpt models/Qwen3.5-0.8B --set math500 --every 1 --thinking 1
touch logs/P2C_DONE
