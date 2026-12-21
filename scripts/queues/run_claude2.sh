#!/bin/bash
cd /workspace/wsp; source /root/vllm-env/bin/activate
while [ ! -f /workspace/pilot/ATTR_DONE ]; do sleep 30; done
run(){ n=$1; shift; [ -f qwen_results/$n.json ] && return; python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.2 --ckpt models/claude2 "$@" > logs/$n.log 2>&1; grep RESULT logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; }
run full_claude2_nothink --set math500 --every 1 --thinking 0 --max-tokens 8192
run full_claude2_think --set math500 --every 1 --thinking 1
run gsm_claude2_think --set gsm8k --every 3 --thinking 1
touch logs/CLAUDE2_DONE
