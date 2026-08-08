#!/usr/bin/env bash
set -euo pipefail
root="${VLM_ROOT:-/var/tmp/vlm}"
"$root/venv/bin/python" -m vlm.evaluation.generate \
  --input "$root/data/sft/eval.jsonl" \
  --candidate-adapter "$root/outputs/dpo/final" \
  --output "$root/reports/generations.jsonl"
"$root/venv/bin/python" -m vlm.evaluation.judge \
  --input "$root/reports/generations.jsonl" \
  --output "$root/reports/judgments.jsonl" \
  --report "$root/reports/evaluation.json"
