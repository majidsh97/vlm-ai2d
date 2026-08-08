#!/usr/bin/env bash
set -euo pipefail
root="${VLM_ROOT:-/var/tmp/vlm}"
"$root/venv/bin/vllm" serve "$root/outputs/final-model" \
  --served-model-name vlm-final \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --port 8000
