# Architecture

## System overview

```text
Hugging Face datasets
        │
        ▼
scripts/data/download_dataset.py
        │ normalize images + JSONL
        ▼
/var/tmp/vlm/data/{sft,dpo}
        │
        ├──────────────► SFT trainer ─────► SFT LoRA adapter
        │                                      │
        │                                      ▼
        └──────────────► DPO trainer ─────► DPO LoRA adapter
                                               │
                         ┌─────────────────────┴──────────────────┐
                         ▼                                        ▼
                 answer generation                        adapter merge
                         │                                        │
                         ▼                                        ▼
                   GPT-4o judge                              vLLM server
                         │                                        │
                         ▼                                        ▼
                 evaluation.json                         benchmark.json
```

## Code topology

```text
src/vlm/
├── config.py
├── data/
│   └── dataset.py
├── training/
│   ├── sft.py
│   └── dpo.py
├── evaluation/
│   ├── generate.py
│   ├── judge.py
│   └── metrics.py
└── serving/
    └── benchmark.py
```

Dependencies flow inward from scripts to package modules. Training may consume
data and configuration modules. Evaluation may consume data artifacts and
configuration but must not mutate training checkpoints. Serving consumes only a
merged model or adapter-backed deployment and writes benchmark reports.

## Runtime topology

Repository files and runtime artifacts are intentionally separated:

```text
repository/                     /var/tmp/vlm/
├── configs/                    ├── venv/
├── docs/                       ├── cache/
├── scripts/                    ├── data/
├── src/                        ├── outputs/
└── tests/                      └── reports/
```

`VLM_ROOT` can relocate the runtime tree, with `/var/tmp/vlm` as the default.

## Data contracts

SFT JSONL:

```json
{"id":"sft-0000001","image":"/absolute/image.jpg","question":"...","answer":"..."}
```

DPO JSONL:

```json
{"id":"dpo-0000001","image":"/absolute/image.jpg","question":"...","chosen":"...","rejected":"..."}
```

Generation JSONL:

```json
{"id":"...","image":"data:image/jpeg;base64,...","question":"...","base_answer":"...","candidate_answer":"..."}
```

Judgment rows add `judge`, `candidate_first`, and `result`, where result is one
of `WIN`, `LOSS`, or `TIE` from the candidate's perspective.

## Training profiles

- Production SFT: Qwen2-VL-7B, BF16, rank-64 LoRA, full-shard FSDP.
- Production DPO: starts from the SFT adapter and uses adapter-disabled logits
  as the reference policy through TRL.
- Local SFT: Qwen2-VL-2B, 4-bit NF4, rank-16 LoRA, one GPU, reduced image area.

The local profile is a compatibility test, not a substitute for production.

## Evaluation protocol

Generation runs base and candidate sequentially so one GPU can be used. The
judge sees the image, question, and randomly ordered answers but not model
identities. Results are persisted after each judgment for restart safety. Win
rate counts a tie as half a win and includes a bootstrap 95% confidence
interval.

## Serving and performance

The final adapter is merged before vLLM startup. vLLM dependencies are installed
separately because their Torch/CUDA compatibility is serving-host specific. The
benchmark uses the OpenAI-compatible endpoint and reports aggregate generated
tokens per wall-clock second; concurrency and output length must accompany any
published throughput number.
