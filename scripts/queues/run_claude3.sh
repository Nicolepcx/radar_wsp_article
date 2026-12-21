#!/bin/bash
# Full-set scoring of the high-effort editor run (claude3). Two lanes share the GPU. Run from /workspace/wsp.
cd /workspace/wsp; source /root/vllm-env/bin/activate
G="--set gsm8k --every 3"; IFE="--set ifeval --split test --every 1"
run(){ n=$1; shift; [ -f qwen_results/$n.json ] && return; python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.42 --ckpt models/claude3 "$@" > logs/$n.log 2>&1; grep RESULT logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; }
( run full_claude3_think --set math500 --every 1 --thinking 1; touch logs/CLAUDE3_A_DONE ) &
( run full_claude3_nothink --set math500 --every 1 --thinking 0 --max-tokens 8192
  run gsm_claude3_nothink $G --thinking 0 --max-tokens 8192
  run ife_claude3_nothink $IFE --thinking 0 --max-tokens 8192
  run gsm_claude3_think $G --thinking 1
  run ife_claude3_think $IFE --thinking 1; touch logs/CLAUDE3_B_DONE ) &
wait; touch logs/CLAUDE3_DONE
