#!/bin/bash
# the stacked model (run 1's early edit + the released edit) on the full sets, thinking on; three jobs side by side on the empty GPU
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/wsp; O=/workspace/r1_done/combo_full; mkdir -p $O; K=/workspace/r1_done/models/combo_early_released
run() { name=$1; shift; for t in 1 2 3 4 5 6; do [ -f $O/$name.json ] && break; python qwen_eval.py --out $O --name $name --gpu-mem 0.3 "$@" > $O/$name.log 2>&1; [ -f $O/$name.json ] || sleep 90; done; }
run full_combo_think --ckpt $K --set math500 --every 1 --thinking 1 &
sleep 240
run gsm_combo_think  --ckpt $K --set gsm8k --every 3 --thinking 1 &
sleep 240
run ife_combo_think  --ckpt $K --set ifeval --every 1 --split test --thinking 1 &
wait; touch $O/ALL_DONE
