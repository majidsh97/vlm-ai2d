# Agent working agreement

## Mission

Maintain a minimal, reproducible pipeline for multimodal SFT, DPO, pairwise
evaluation, and vLLM serving. Prefer a complete and testable path over broad
framework abstractions.

## Repository boundaries

- Commit source, configuration, tests, scripts, and documentation here.
- Store environments, model weights, datasets, caches, checkpoints, generated
  answers, and reports under `${VLM_ROOT:-/var/tmp/vlm}`.
- Never commit secrets, images from downloaded datasets, model weights, or
  generated evaluation payloads.
- Do not delete or replace existing experiment outputs unless explicitly asked.

## Structure

- `src/vlm/data`: normalized dataset contracts and validation.
- `src/vlm/training`: SFT and DPO training entry points.
- `src/vlm/evaluation`: answer generation, LLM judging, and metrics.
- `src/vlm/serving`: vLLM-oriented performance measurement.
- `configs/training`: hardware and training profiles.
- `configs/evaluation`: evaluation protocols.
- `scripts`: thin operational wrappers grouped by pipeline stage.
- `docs`: goals, architecture, and engineering decisions.

Keep business logic in `src/vlm`. Shell and Python files under `scripts` should
only parse operational arguments or compose package entry points.

## Change rules

1. Preserve the JSONL contracts documented in `docs/ARCHITECTURE.md`, or update
   the schema, downloader, tests, and documentation together.
2. Keep the 7B/FSDP production profile separate from the 2B/QLoRA local profile.
3. Treat training time, win rate, and throughput as measured results, never as
   configuration guarantees.
4. Randomize candidate position in pairwise judging and keep evaluations
   resumable.
5. Record model IDs, dataset revisions, seeds, generation parameters, judge
   model, GPU type, and package versions for reported experiments.

## Required verification

For ordinary code changes run:

```bash
/var/tmp/vlm/venv/bin/ruff check src scripts tests
/var/tmp/vlm/venv/bin/python -m pytest -q
```

For training changes, also instantiate the relevant TRL configuration and run
the 31-example local smoke profile when compatible GPU access is available:

```bash
make train-local
```

Do not launch the four-A100 training target from a workstation or shared node
without confirming the GPU allocation first.
