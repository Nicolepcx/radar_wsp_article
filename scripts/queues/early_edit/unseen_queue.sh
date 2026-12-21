#!/bin/bash
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/wsp
run() { name=$1; ck=$2; shift 2; [ -f /workspace/edit/unseen/$name.json ] || python qwen_eval.py --ckpt $ck --out /workspace/edit/unseen --name $name --set math500 --every 5 --offset 2 --full-texts 1 --gpu-mem 0.85 "$@" > /workspace/edit/unseen/$name.log 2>&1; }
E=/workspace/edit/models
run orig_nothink models/Qwen3.5-0.8B --thinking 0 --max-tokens 4096 --samples 4
run attn_nothink $E/w16_a10_L10-15_attn --thinking 0 --max-tokens 4096 --samples 4
run attn_ctrl_nothink $E/w16_a10_L10-15_attn_ctrl --thinking 0 --max-tokens 4096 --samples 4
run gate_nothink $E/gate_b34 --thinking 0 --max-tokens 4096 --samples 4
run l1014_nothink $E/w15_a10_L10-14_attn --thinking 0 --max-tokens 4096 --samples 4
touch /workspace/edit/unseen/NOTHINK_DONE
run attn_think $E/w16_a10_L10-15_attn --thinking 1 --samples 2
run full_think $E/w16_a10_L10-15 --thinking 1 --samples 2
run orig_think models/Qwen3.5-0.8B --thinking 1 --samples 2
touch /workspace/edit/unseen/ALL_DONE
