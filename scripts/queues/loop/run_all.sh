#!/bin/bash
# feedback-retry harness: unedited model with thinking off now; run 1's edit with thinking on once the editor run has ended
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/retry; mkdir -p out logs
serve() { vllm serve $1 --served-model-name $2 --port $3 --dtype bfloat16 --max-model-len $4 --seed 0 --gpu-memory-utilization 0.3 --kv-cache-memory-bytes $5 > logs/server_$2.log 2>&1 & SP=$!
          for i in $(seq 1 240); do curl -s localhost:$3/v1/models > /dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 5; done; return 1; }
up() { for t in 1 2 3 4 5 6; do serve "$@" && return 0; kill $SP 2>/dev/null; sleep 120; done; return 1; }
H() { name=$1; shift; grep -q ALL_DONE logs/$name.log 2>/dev/null || python harness_retry.py --out out/$name.jsonl "$@" > logs/$name.log 2>&1; }

up /workspace/wsp/models/Qwen3.5-0.8B base 8101 8192 3221225472 || exit 1
H base_math_precise --served base --port 8101 --set math500 --thinking 0 --ids ids_math_unseen.json --feedback precise
H base_math_none    --served base --port 8101 --set math500 --thinking 0 --ids ids_math_unseen.json --feedback none
H base_ife_precise  --served base --port 8101 --set ifeval  --thinking 0 --ids ids_ife_test.json --feedback precise
H base_ife_none     --served base --port 8101 --set ifeval  --thinking 0 --ids ids_ife_test.json --feedback none
kill $SP; wait $SP 2>/dev/null; touch STAGE_A_DONE

until [ -f /workspace/ABLATION_DONE ] && [ -f /workspace/edit/EDITOR_DONE ]; do sleep 60; done
up /workspace/r1_done/models/w16_a10_L10-15_attn early 8102 36864 9663676416 || exit 1
E="--served early --port 8102 --set math500 --thinking 1 --ids ids_math_unseen.json"
H early_think_precise_esc   $E --feedback precise --budgets 4096,8192,16384,32768
H early_think_none_esc      $E --feedback none    --budgets 4096,8192,16384,32768
H early_think_precise_const $E --feedback precise --budgets 32768
kill $SP; wait $SP 2>/dev/null; touch STAGE_B_DONE
