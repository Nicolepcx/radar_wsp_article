#!/bin/bash
# full sets for the early attention edit (run 1), shared GPU with the ablation
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/wsp
O=/workspace/r1_done/full; E=/workspace/r1_done/models/w16_a10_L10-15_attn; C=/workspace/r1_done/models/w16_a10_L10-15_attn_ctrl
run() { name=$1; shift; [ -f $O/$name.json ] || python qwen_eval.py --out $O --name $name --gpu-mem 0.5 "$@" > $O/$name.log 2>&1; grep -h "^RESULT" $O/$name.log | cut -c1-600 >> $O/summary.log; }
run full_early_think --ckpt $E --set math500 --every 1 --thinking 1
run gsm_early_think  --ckpt $E --set gsm8k --every 3 --thinking 1
run ife_early_think  --ckpt $E --set ifeval --every 1 --split test --thinking 1
run harness_early_think_unseen --ckpt $E --set math500 --every 5 --offset 2 --thinking 1 --samples 4
run early_ctrl_think_unseen    --ckpt $C --set math500 --every 5 --offset 2 --thinking 1
run full_early_nothink --ckpt $E --set math500 --every 1 --thinking 0 --max-tokens 8192
touch $O/FULL_DONE
