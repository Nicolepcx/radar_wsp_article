#!/bin/bash
# released edit (p50c), thinking on, engineered retry loop (budgets 16384,32768,32768, 3 attempts, precise feedback), all 500 MATH-500 problems
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
# [one line removed for this repository: it waited for an unrelated job on the same machine to finish]
cd /workspace/retry
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 40000 ]; do sleep 30; done
for t in 1 2 3 4; do
  vllm serve /workspace/wsp/models/p50c --served-model-name released --port 8108 --dtype bfloat16 --max-model-len 36864 --seed 0 --gpu-memory-utilization 0.8 --kv-cache-memory-bytes 32212254720 > logs/server_full_released.log 2>&1 & SP=$!
  ok=0; for i in $(seq 1 240); do curl -s localhost:8108/v1/models > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 5; done
  [ $ok = 1 ] && break; kill $SP 2>/dev/null; sleep 60; done
[ $ok = 1 ] || exit 1
for t in 1 2 3; do grep -q ALL_DONE logs/full_released_think_precise_big.log 2>/dev/null && break
  python harness_retry.py --out out/full_released_think_precise_big.jsonl --served released --port 8108 --set math500 --thinking 1 --feedback precise --budgets 16384,32768,32768 --attempts 3 >> logs/full_released_think_precise_big.log 2>&1; done
kill $SP; wait $SP 2>/dev/null
touch /workspace/retry/REL2_DONE
