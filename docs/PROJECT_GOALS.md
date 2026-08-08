# Project goals

## Primary outcome

Produce and evaluate an instruction-following Qwen2-VL model through supervised
fine-tuning and preference optimization, then serve it with measured inference
performance.

## Production targets

| Stage | Target | Evidence required |
|---|---|---|
| SFT | Qwen2-VL-7B, LoRA rank 64, FSDP on 4× A100 40 GB | Completed checkpoint, training log, GPU inventory, wall time around 6 hours |
| DPO | 12,000 curated image-question preference pairs | Dataset manifest, completed adapter, loss log |
| Quality | Candidate pairwise win rate improves from a roughly 51% baseline/control to 67% | Frozen evaluation split, GPT-4o judgments, wins/losses/ties, 95% bootstrap interval |
| Serving | vLLM on one A100 reaches 180 generated tokens/s | Machine-readable benchmark report with concurrency and token counts |

Targets are hypotheses until measured. A run that does not reach a target is
still recorded; results must not be edited to match the target.

## Development milestone achieved

The local functional profile has completed one real end-to-end SFT run:

- Qwen2-VL-2B-Instruct in 4-bit NF4.
- LoRA rank 16 on one RTX 3070 8 GB.
- 31 SFT training records and one held-out record.
- Four optimizer steps in 14.66 seconds.
- Loss moved from 16.47 at the first logged step to 15.37 at the last.
- Adapter saved and reloaded for held-out multimodal generation.

This proves plumbing and hardware feasibility for the local profile; it is not
evidence that model quality improved.

The larger local AI2D experiment uses a fixed seed-42 80/20 split, trains only
on the 1,947 training records, and reserves 487 records for paired base-versus-
adapter exact-choice evaluation. Its results belong in this document only after
the run completes and `ai2d-accuracy.json` exists.

### AI2D measured result

The three-epoch local run completed on one RTX 3070 in 39 minutes 52 seconds.
On the 487-example held-out split, greedy exact-choice accuracy changed from
93.02% for the base model to 95.07% for the adapted model: an absolute gain of
2.05 percentage points. A paired bootstrap with 5,000 resamples gave a 95%
interval of +0.62 to +3.70 points. Neither model produced an invalid answer.

This is evidence of improvement on the fixed AI2D split, not evidence of broad
vision-language improvement or achievement of the production 7B/DPO target.

## Acceptance criteria

1. Dataset downloads are bounded, resumable through the HF cache, normalized,
   and validated before training.
2. The local smoke profile can save and reload an adapter on an 8-GB GPU.
3. The production SFT and DPO jobs launch via four-process `torchrun` and FSDP.
4. Base and candidate outputs use the same prompts and decoding settings.
5. Pairwise judging is blinded, position-randomized, cached, and reports ties.
6. Serving reports generated tokens divided by wall-clock time and captures its
   benchmark parameters.

## Non-goals for the minimal version

- A web UI, database, workflow orchestrator, or custom experiment platform.
- Reimplementing Transformers, PEFT, TRL, FSDP, or vLLM internals.
- Claiming the production targets from local 2B smoke-test results.
