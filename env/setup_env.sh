#!/bin/bash
set -x
uv venv /root/vllm-env --python 3.12 && uv pip install --python /root/vllm-env/bin/python -r /workspace/wsp/freeze.txt --index-strategy unsafe-best-match && echo ENV_OK
for m in Qwen3.5-0.8B Qwen3.5-4B; do /root/vllm-env/bin/hf download Qwen/$m --local-dir /workspace/wsp/models/$m && echo MODEL_OK $m; done
sha256sum /workspace/wsp/models/Qwen3.5-0.8B/*.safetensors
git clone -q https://github.com/RikiyaT/lm_understand-logs.git && git -C lm_understand-logs checkout -q 4d09ba6d6a7e891dd8063974dfe81b3d78e3494f && echo CLONE_OK
echo SETUP_END
