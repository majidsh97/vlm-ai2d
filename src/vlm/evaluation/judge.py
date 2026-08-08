from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from openai import OpenAI

from vlm.config import read_jsonl, write_jsonl
from vlm.evaluation.metrics import bootstrap_interval, win_rate

RUBRIC = """Compare two answers to the image question for correctness, relevance, and clarity.
Return exactly A, B, or TIE. Question: {question}\nAnswer A: {a}\nAnswer B: {b}"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL with question, base_answer, candidate_answer")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    client, rng = OpenAI(), random.Random(args.seed)
    done_path = Path(args.output)
    done = read_jsonl(done_path) if done_path.exists() else []
    seen = {row["id"] for row in done}
    for row in read_jsonl(args.input):
        if row["id"] in seen:
            continue
        candidate_first = bool(rng.getrandbits(1))
        a = row["candidate_answer"] if candidate_first else row["base_answer"]
        b = row["base_answer"] if candidate_first else row["candidate_answer"]
        response = client.responses.create(
            model=args.model,
            input=[{"role": "user", "content": [
                {"type": "input_image", "image_url": row["image"]},
                {"type": "input_text", "text": RUBRIC.format(question=row["question"], a=a, b=b)},
            ]}],
        ).output_text.strip().upper()
        result = "TIE" if response == "TIE" else ("WIN" if (response == "A") == candidate_first else "LOSS")
        done.append({**row, "judge": args.model, "candidate_first": candidate_first, "result": result})
        write_jsonl(done_path, done)
    labels = [row["result"] for row in done]
    report = win_rate(labels)
    report["confidence_interval_95"] = bootstrap_interval(labels, seed=args.seed)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
