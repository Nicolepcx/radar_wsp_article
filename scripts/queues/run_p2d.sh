#!/bin/bash
cd /workspace/wsp; source /root/vllm-env/bin/activate
n=full_p50c_randdir_think
python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.3 --ckpt models/p50c_randdir --set math500 --every 1 --thinking 1 > logs/$n.log 2>&1
grep "^RESULT" logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; touch logs/P2D_DONE
