from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor

from vlm.config import read_jsonl, write_jsonl
from vlm.evaluation.generate import answer, load_model


def choice(text: str) -> str | None:
    matches = re.findall(r"(?:ANSWER\s*:\s*)?\b([A-D])\b", text.upper())
    return matches[-1] if matches else None


def paired_interval(rows: list[dict], samples: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    deltas = []
    for _ in range(samples):
        sample = rng.choices(rows, k=len(rows))
        deltas.append(sum(r["candidate_correct"] - r["base_correct"] for r in sample) / len(sample))
    deltas.sort()
    return deltas[int(samples * 0.025)], deltas[int(samples * 0.975)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--base", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    source = read_jsonl(args.input)
    output_path = Path(args.output)
    existing = read_jsonl(output_path) if output_path.exists() else []
    by_id = {row["id"]: row for row in existing}
    processor = AutoProcessor.from_pretrained(args.base, cache_dir="/var/tmp/vlm/cache")

    for label, adapter in (("base", None), ("candidate", args.adapter)):
        model = load_model(args.base, adapter, load_in_4bit=True)
        for row in source:
            result = by_id.setdefault(row["id"], {
                "id": row["id"], "question": row["question"], "reference": choice(row["answer"])
            })
            answer_key = f"{label}_answer"
            if answer_key in result:
                continue
            image = Image.open(row["image"]).convert("RGB")
            generated = answer(model, processor, image, row["question"], args.max_new_tokens)
            result[answer_key] = generated
            result[f"{label}_choice"] = choice(generated)
            write_jsonl(output_path, list(by_id.values()))
        del model
        torch.cuda.empty_cache()

    rows = list(by_id.values())
    for row in rows:
        row["base_correct"] = int(row["base_choice"] == row["reference"])
        row["candidate_correct"] = int(row["candidate_choice"] == row["reference"])
    total = len(rows)
    base_accuracy = sum(r["base_correct"] for r in rows) / total
    candidate_accuracy = sum(r["candidate_correct"] for r in rows) / total
    report = {
        "model": args.base,
        "adapter": args.adapter,
        "dataset": args.input,
        "dataset_source": "HuggingFaceM4/the_cauldron:ai2d",
        "split_seed": 42,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "examples": total,
        "base_accuracy": base_accuracy,
        "candidate_accuracy": candidate_accuracy,
        "absolute_improvement": candidate_accuracy - base_accuracy,
        "improvement_95_ci": paired_interval(rows),
        "base_invalid": sum(r["base_choice"] is None for r in rows),
        "candidate_invalid": sum(r["candidate_choice"] is None for r in rows),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
