# Minimal Qwen2-VL training pipeline

An end-to-end baseline for LoRA SFT, multimodal DPO, GPT-4o pairwise evaluation,
and vLLM serving. Runtime artifacts live under `/var/tmp/vlm`; only code and
configuration live in this repository.

## Results

Fine-tuning improved held-out AI2D accuracy from **93.02% to 95.07%**, an
absolute gain of **2.05 percentage points** with a paired bootstrap 95%
confidence interval of **+0.62 to +3.70 points**.

See [project goals](docs/PROJECT_GOALS.md) for measurable targets and
[architecture](docs/ARCHITECTURE.md) for package boundaries, data contracts,
and runtime flow.

## Quick start

```bash
make setup
source /var/tmp/vlm/venv/bin/activate
make download-sft     # up to 50k AI2D examples (the subset currently has fewer)
make download-dpo     # exactly 12k RLAIF-V examples
make train-sft        # torchrun/FSDP on 4 GPUs
make train-dpo
python scripts/training/merge_adapter.py
make serve            # run in one terminal
make benchmark        # run in another terminal
```

On an 8-GB development GPU, run the real 2B QLoRA smoke training instead:

```bash
make train-local
```

Install vLLM separately on the serving GPU after confirming its CUDA/Torch
compatibility:

```bash
make setup-serving
```

Use a tiny download while validating the environment:

```bash
/var/tmp/vlm/venv/bin/python scripts/data/download_dataset.py sft --limit 32
/var/tmp/vlm/venv/bin/python scripts/data/download_dataset.py dpo --limit 32
```

Override the source without changing code:

```bash
python scripts/data/download_dataset.py sft --dataset HuggingFaceM4/the_cauldron --subset scienceqa --limit 10000
python scripts/data/download_dataset.py dpo --dataset trl-lib/rlaif-v --limit 12000
```

The downloader saves decoded JPEG images and normalized `train.jsonl` and
`eval.jsonl` manifests in `/var/tmp/vlm/data/{sft,dpo}`. The complete Cauldron
is very large; always choose subsets and limits intentionally and review each
source dataset's license.

## Evaluation input

Generate `/var/tmp/vlm/reports/generations.jsonl` with these fields before
running `make evaluate`:

```json
{"id":"1","image":"data:image/jpeg;base64,...","question":"What is shown?","base_answer":"...","candidate_answer":"..."}
```

`make evaluate` first generates this file for both models; it is documented here
to make the evaluation boundary explicit. The judge randomizes answer order, caches every completed result, counts ties as
half a win, and writes a bootstrap 95% confidence interval. Set
`OPENAI_API_KEY` before starting it.

## Storage layout

```text
/var/tmp/vlm/
├── venv/
├── cache/
├── data/{sft,dpo}/
├── outputs/{sft,dpo,final-model}/
└── reports/
```

Training duration, win rate, and throughput are measured outcomes rather than
guarantees. Record GPU model, package versions, dataset revision, generation
settings, and benchmark concurrency with every final report.
