---
base_model: Qwen/Qwen2-VL-2B-Instruct
library_name: peft
pipeline_tag: image-text-to-text
tags:
  - qwen2-vl
  - vision-language
  - peft
  - qlora
  - ai2d
datasets:
  - HuggingFaceM4/the_cauldron
license: apache-2.0
---

# Qwen2-VL-2B AI2D QLoRA adapter

This repository contains a PEFT/LoRA adapter for
`Qwen/Qwen2-VL-2B-Instruct`, fine-tuned on the AI2D subset of
`HuggingFaceM4/the_cauldron`.

## Evaluation results

Evaluation used a fixed seed-42 80/20 split. The adapter was trained only on
the 1,947 training records and evaluated against the unchanged base model on
487 held-out records.

| Model | Exact-choice accuracy | Valid answers |
|---|---:|---:|
| Qwen2-VL-2B-Instruct | 93.02% | 487/487 |
| Qwen2-VL-2B-Instruct + adapter | **95.07%** | 487/487 |

The absolute improvement was **+2.05 percentage points**. A paired bootstrap
with 5,000 resamples gave a 95% confidence interval of **+0.62 to +3.70
percentage points**.

Answers were generated greedily with at most 16 new tokens and parsed as an
exact multiple-choice response from A through D.

## Training

| Setting | Value |
|---|---|
| Method | 4-bit NF4 QLoRA |
| LoRA rank / alpha | 16 / 32 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Epochs | 3 |
| Learning rate | 1e-4 |
| Effective batch size | 8 |
| Maximum sequence length | 512 |
| Training records | 1,947 |
| Training time | 39 minutes 52 seconds |
| GPU | NVIDIA GeForce RTX 3070 8 GB |
| PyTorch | 2.13.0+cu130 |
| Transformers | 5.14.1 |

Loss was applied only to assistant-completion tokens. The vision input was
bounded between 16 and 256 image patches.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base_id = "Qwen/Qwen2-VL-2B-Instruct"
adapter_id = "YOUR_ACCOUNT/YOUR_REPOSITORY"

processor = AutoProcessor.from_pretrained(base_id)
model = AutoModelForImageTextToText.from_pretrained(base_id, device_map="auto")
model = PeftModel.from_pretrained(model, adapter_id)
```

## Limitations

This adapter was optimized and evaluated on AI2D multiple-choice diagram
questions. The result supports improvement on this fixed held-out split only;
it does not establish general VLM improvement. It was not trained using the
project's production 7B/FSDP or DPO configurations. AI2D and each component of
The Cauldron remain subject to their source licensing conditions.
