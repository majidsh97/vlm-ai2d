from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset, Image

from vlm.config import read_jsonl


def validate_row(row: dict[str, Any], kind: str) -> None:
    required = {"id", "image", "question"}
    required |= {"answer"} if kind == "sft" else {"chosen", "rejected"}
    missing = required - row.keys()
    if missing:
        raise ValueError(f"{row.get('id', '<unknown>')}: missing {sorted(missing)}")
    if not Path(row["image"]).is_file():
        raise FileNotFoundError(f"{row['id']}: image does not exist: {row['image']}")


def messages(question: str, image: str | None = None, answer: str | None = None) -> list[dict[str, Any]]:
    result = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}
    ]}]
    if answer is not None:
        result.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return result


def load_sft(path: str, completion_only: bool = False) -> Dataset:
    rows = read_jsonl(path)
    for row in rows:
        validate_row(row, "sft")
    if completion_only:
        examples = [{
            "prompt": messages(r["question"]),
            "completion": [{
                "role": "assistant", "content": [{"type": "text", "text": r["answer"]}]
            }],
            "image": r["image"],
        } for r in rows]
    else:
        examples = [
            {"messages": messages(r["question"], answer=r["answer"]), "image": r["image"]} for r in rows
        ]
    dataset = Dataset.from_list(examples)
    return dataset.cast_column("image", Image())


def load_dpo(path: str) -> Dataset:
    rows = read_jsonl(path)
    for row in rows:
        validate_row(row, "dpo")
    return Dataset.from_list([{
        "prompt": messages(r["question"], r["image"]),
        "chosen": [{"role": "assistant", "content": [{"type": "text", "text": r["chosen"]}]}],
        "rejected": [{"role": "assistant", "content": [{"type": "text", "text": r["rejected"]}]}],
    } for r in rows])
