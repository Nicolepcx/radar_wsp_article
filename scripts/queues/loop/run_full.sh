#!/bin/bash
# engineered retry loop (escalating budgets, precise feedback), thinking on, all 500 MATH-500 problems: run 1 edit and stacked model in parallel
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/retry
job() { name=$1; K=$2; port=$3
  for t in 1 2 3 4 5 6; do
    vllm serve $K --served-model-name $name --port $port --dtype bfloat16 --max-model-len 36864 --seed 0 --gpu-memory-utilization 0.45 --kv-cache-memory-bytes 17179869184 > logs/server_full_$name.log 2>&1 & SP=$!
    ok=0; for i in $(seq 1 240); do curl -s localhost:$port/v1/models > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 5; done
    [ $ok = 1 ] && break; kill $SP 2>/dev/null; sleep 90; done
  [ $ok = 1 ] || return 1
  for t in 1 2 3; do grep -q ALL_DONE logs/full_${name}_think_precise_esc.log 2>/dev/null && break
    python harness_retry.py --out out/full_${name}_think_precise_esc.jsonl --served $name --port $port --set math500 --thinking 1 --feedback precise --budgets 4096,8192,16384,32768 >> logs/full_${name}_think_precise_esc.log 2>&1; done
  kill $SP; wait $SP 2>/dev/null; }
job early /workspace/r1_done/models/w16_a10_L10-15_attn 8104 & sleep 240
job combo /workspace/r1_done/models/combo_early_released 8105 &
wait
touch /workspace/retry/FULL_LOOP_DONE
