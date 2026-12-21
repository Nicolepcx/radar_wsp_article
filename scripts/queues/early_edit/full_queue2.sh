#!/bin/bash
# full sets for the early attention edit (run 1), shared GPU with the ablation
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/wsp
O=/workspace/r1_done/full; E=/workspace/r1_done/models/w16_a10_L10-15_attn; C=/workspace/r1_done/models/w16_a10_L10-15_attn_ctrl
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
run() { name=$1; shift; for t in $(seq 1 60); do [ -f $O/$name.json ] && break; until [ "$(free)" -ge 15000 ]; do sleep 30; done; python qwen_eval.py --out $O --name $name --gpu-mem 0.3 "$@" > $O/$name.log 2>&1; [ -f $O/$name.json ] || sleep 60; done; grep -h "^RESULT" $O/$name.log | cut -c1-600 >> $O/summary2.log; }
K=/workspace/r1_done/models/combo_early_released
run combo_think_unseen   --ckpt $K --set math500 --every 5 --offset 2 --thinking 1
run combo_nothink_unseen --ckpt $K --set math500 --every 5 --offset 2 --thinking 0 --max-tokens 4096 --samples 4
run full_early_think --ckpt $E --set math500 --every 1 --thinking 1
run gsm_early_think  --ckpt $E --set gsm8k --every 3 --thinking 1
run ife_early_think  --ckpt $E --set ifeval --every 1 --split test --thinking 1
run harness_early_think_unseen --ckpt $E --set math500 --every 5 --offset 2 --thinking 1 --samples 4
run early_ctrl_think_unseen    --ckpt $C --set math500 --every 5 --offset 2 --thinking 1
run full_early_nothink --ckpt $E --set math500 --every 1 --thinking 0 --max-tokens 8192
touch $O/FULL_DONE2
