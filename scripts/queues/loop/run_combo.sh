#!/bin/bash
# the stacked model with thinking on under the harnesses, 100 unseen problems: plain agreement harness (4 samples), then the retry loop
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
K=/workspace/r1_done/models/combo_early_released; O=/workspace/r1_done/combo_full
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
waitfree() { until [ "$(free)" -ge 15000 ]; do sleep 30; done; }
cd /workspace/retry
for t in 1 2 3 4 5 6; do waitfree
  vllm serve $K --served-model-name combo --port 8103 --dtype bfloat16 --max-model-len 36864 --seed 0 --gpu-memory-utilization 0.3 --kv-cache-memory-bytes 9663676416 > logs/server_combo.log 2>&1 & SP=$!
  ok=0; for i in $(seq 1 240); do curl -s localhost:8103/v1/models > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 5; done
  [ $ok = 1 ] && break; kill $SP 2>/dev/null; sleep 90; done
[ $ok = 1 ] || exit 1
H() { name=$1; shift; grep -q ALL_DONE logs/$name.log 2>/dev/null || python harness_retry.py --out out/$name.jsonl "$@" > logs/$name.log 2>&1; }
E="--served combo --port 8103 --set math500 --thinking 1 --ids ids_math_unseen.json"
H combo_think_precise_esc $E --feedback precise --budgets 4096,8192,16384,32768
H combo_think_none_esc    $E --feedback none    --budgets 4096,8192,16384,32768
kill $SP; wait $SP 2>/dev/null
cd /workspace/wsp
for t in 1 2 3 4 5 6; do [ -f $O/harness_combo_think_unseen.json ] && break; waitfree; python qwen_eval.py --out $O --name harness_combo_think_unseen --gpu-mem 0.3 --ckpt $K --set math500 --every 5 --offset 2 --thinking 1 --samples 4 > $O/harness_combo_think_unseen.log 2>&1; done
touch /workspace/retry/COMBO_DONE
