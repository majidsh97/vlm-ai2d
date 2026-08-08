#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import os
import random
import sys
from pathlib import Path

from datasets import load_dataset
from PIL import Image

from vlm.config import write_jsonl


def text_value(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        for item in value:
            found = text_value(item)
            if found:
                return found
    if isinstance(value, dict):
        for key in ("text", "value", "content"):
            found = text_value(value.get(key))
            if found:
                return found
    return None


def save_image(value, path: Path) -> str:
    if isinstance(value, list):
        value = value[0]
    if isinstance(value, dict) and "path" in value:
        value = Image.open(value["path"])
    if not isinstance(value, Image.Image):
        raise TypeError(f"Unsupported image value: {type(value).__name__}")
    path.parent.mkdir(parents=True, exist_ok=True)
    value.convert("RGB").save(path, quality=95)
    return str(path.resolve())


def normalize_sft(row, idx, image_path):
    conversations = row.get("texts") or row.get("conversations") or row.get("messages")
    if conversations and isinstance(conversations, list):
        first = conversations[0]
        if isinstance(first, dict) and "user" in first and "assistant" in first:
            question, answer = text_value(first["user"]), text_value(first["assistant"])
        else:
            question = text_value(first)
            answer = text_value(conversations[1]) if len(conversations) > 1 else None
    else:
        question = text_value(row.get("question") or row.get("prompt"))
        answer = text_value(row.get("answer") or row.get("response"))
    if not question or not answer:
        raise ValueError("could not locate question/answer")
    return {"id": f"sft-{idx:07d}", "image": image_path, "question": question, "answer": answer}


def normalize_dpo(row, idx, image_path):
    question = text_value(row.get("prompt") or row.get("pompt") or row.get("question"))
    chosen, rejected = text_value(row.get("chosen")), text_value(row.get("rejected"))
    if not question or not chosen or not rejected:
        raise ValueError("could not locate prompt/chosen/rejected")
    return {"id": f"dpo-{idx:07d}", "image": image_path, "question": question,
            "chosen": chosen, "rejected": rejected}


def main():
    parser = argparse.ArgumentParser(description="Download and normalize a multimodal HF dataset")
    parser.add_argument("kind", choices=["sft", "dpo"])
    parser.add_argument("--dataset")
    parser.add_argument("--subset")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--eval-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", default=os.environ.get("VLM_ROOT", "/var/tmp/vlm"))
    parser.add_argument("--output-name", help="Directory name under data/ (defaults to kind)")
    parser.add_argument("--materialize", action="store_true", help="Load the full source before selecting")
    args = parser.parse_args()
    dataset_id = args.dataset or ("HuggingFaceM4/the_cauldron" if args.kind == "sft" else "trl-lib/rlaif-v")
    subset = args.subset if args.subset is not None else ("ai2d" if args.kind == "sft" else None)
    out = Path(args.root) / "data" / (args.output_name or args.kind)
    images = out / "images"
    ds = load_dataset(
        dataset_id,
        subset,
        split=args.split,
        cache_dir=str(Path(args.root) / "cache"),
        streaming=not args.materialize,
    )
    if args.materialize:
        ds = ds.shuffle(seed=args.seed).select(range(min(args.limit, len(ds))))
    else:
        ds = ds.shuffle(seed=args.seed, buffer_size=max(1000, args.limit))
    rows, failures = [], 0
    selected = ds if args.materialize else itertools.islice(ds, args.limit)
    for idx, row in enumerate(selected):
        try:
            raw_image = row.get("image") or row.get("images")
            image_path = save_image(raw_image, images / f"{idx:07d}.jpg")
            normalizer = normalize_sft if args.kind == "sft" else normalize_dpo
            rows.append(normalizer(row, idx, image_path))
        except (KeyError, IndexError, OSError, TypeError, ValueError) as exc:
            failures += 1
            print(f"skip row {idx}: {exc}", file=sys.stderr)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    eval_count = max(1, round(len(rows) * args.eval_ratio)) if len(rows) > 1 else 0
    write_jsonl(out / "eval.jsonl", rows[:eval_count])
    write_jsonl(out / "train.jsonl", rows[eval_count:])
    print(f"saved train={len(rows)-eval_count} eval={eval_count} skipped={failures} under {out}")
    # datasets/PyArrow can leave decoder threads alive on Python 3.13. All data
    # is durable at this point, so avoid a known interpreter-finalization abort.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
