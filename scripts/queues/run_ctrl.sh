#!/bin/bash
export PATH=/root/vllm-env/bin:$PATH
cd /workspace/wsp
while [ ! -f logs/ALL_DONE ]; do sleep 30; done
python qwen_eval.py --out qwen_results --name p50c_randdir_think --ckpt models/p50c_randdir --thinking 1 > logs/p50c_randdir_think.log 2>&1
grep "^RESULT" logs/p50c_randdir_think.log >> logs/summary.log || echo "FAILED p50c_randdir_think" >> logs/summary.log
touch logs/CTRL_DONE
