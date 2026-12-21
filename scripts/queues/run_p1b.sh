#!/bin/bash
cd /workspace/wsp; source /root/vllm-env/bin/activate
run(){ n=$1; shift; [ -f qwen_results/$n.json ] && return; python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.36 "$@" > logs/$n.log 2>&1; grep "^RESULT" logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; }
case $1 in
A) run gsm_claude2_think --ckpt models/claude2 --set gsm8k --every 3 --thinking 1 ;;
B) run full_p50c_randdir_think --ckpt models/p50c_randdir --set math500 --every 1 --thinking 1 ;;
esac
touch logs/P1B_$1_DONE
