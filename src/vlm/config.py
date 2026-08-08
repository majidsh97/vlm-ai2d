from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml


def expand(value: str) -> str:
    root = os.environ.get("VLM_ROOT", "/var/tmp/vlm")
    return os.path.expandvars(value.replace("${VLM_ROOT}", root))


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    return _expand_tree(cfg)


def _expand_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_tree(item) for item in value]
    return expand(value) if isinstance(value, str) else value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
