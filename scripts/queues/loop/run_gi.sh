#!/bin/bash
# engineered retry loop on GSM8K (440) and IFEval test (271): stacked model with thinking on; unedited model, thinking off, on GSM8K as the like-for-like loop baseline
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/retry
up() { vllm serve $1 --served-model-name $2 --port $3 --dtype bfloat16 --max-model-len $4 --seed 0 --gpu-memory-utilization $5 --kv-cache-memory-bytes $6 > logs/server_gi_$2.log 2>&1 & SP=$!
  for i in $(seq 1 240); do curl -s localhost:$3/v1/models > /dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 5; done; return 1; }
H() { name=$1; shift; for t in 1 2 3; do grep -q ALL_DONE logs/$name.log 2>/dev/null && break; python harness_retry.py --out out/$name.jsonl "$@" >> logs/$name.log 2>&1; done; }
( up /workspace/r1_done/models/combo_early_released combo 8106 36864 0.5 19327352832 || exit 1
  E="--served combo --port 8106 --thinking 1 --feedback precise --budgets 4096,8192,16384,32768"
  H gsm_combo_think_precise_esc $E --set gsm8k --ids ids_gsm_radar.json
  H ife_combo_think_precise_esc $E --set ifeval --ids ids_ife_test.json
  kill $SP; wait $SP 2>/dev/null ) &
sleep 240
( up /workspace/wsp/models/Qwen3.5-0.8B base 8107 8192 0.2 3221225472 || exit 1
  H gsm_base_nothink_precise --served base --port 8107 --set gsm8k --thinking 0 --feedback precise --ids ids_gsm_radar.json
  kill $SP; wait $SP 2>/dev/null ) &
wait
touch /workspace/retry/GI_DONE
