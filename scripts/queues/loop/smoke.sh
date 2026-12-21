#!/bin/bash
export PATH=/root/vllm-env/bin:$PATH NLTK_DATA=/workspace/wsp/nltk_data
cd /workspace/retry
uv pip install -q --python /root/vllm-env/bin/python --target /root/lg_site langgraph > lg_install.log 2>&1
python - <<'PY'
import json
r=[json.loads(l) for l in open("/workspace/wsp/bench/ifeval.jsonl")]
json.dump([i for i,x in enumerate(r) if x["split"]=="test"],open("ids_ife_test.json","w")); json.dump([i for i,x in enumerate(r) if x["split"]=="dev"][:6],open("ids_ife_smoke.json","w"))
json.dump(list(range(2,500,5)),open("ids_math_unseen.json","w")); json.dump(list(range(3,500,5))[:12],open("ids_math_smoke.json","w"))
PY
vllm serve /workspace/wsp/models/Qwen3.5-0.8B --served-model-name base --port 8101 --dtype bfloat16 --max-model-len 8192 --seed 0 --gpu-memory-utilization 0.2 --kv-cache-memory-bytes 3221225472 > server_smoke.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s localhost:8101/v1/models > /dev/null && break; sleep 5; done
rm -f smoke_math.jsonl smoke_ife.jsonl
python harness_retry.py --served base --port 8101 --set math500 --thinking 0 --ids ids_math_smoke.json --out smoke_math.jsonl --feedback precise > smoke_math.log 2>&1
python harness_retry.py --served base --port 8101 --set ifeval --thinking 0 --ids ids_ife_smoke.json --out smoke_ife.jsonl --feedback precise > smoke_ife.log 2>&1
kill $SP; touch SMOKE_DONE
