import json

import pytest
from PIL import Image

from vlm.data import load_dpo, load_sft


def write(path, row):
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_load_formats(tmp_path):
    image = tmp_path / "image.jpg"
    Image.new("RGB", (8, 8)).save(image)
    sft, dpo = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl"
    write(sft, {"id": "1", "image": str(image), "question": "What?", "answer": "A square."})
    write(dpo, {"id": "2", "image": str(image), "question": "What?", "chosen": "A square.", "rejected": "A circle."})
    assert len(load_sft(str(sft))) == 1
    assert len(load_dpo(str(dpo))) == 1


def test_missing_image_is_rejected(tmp_path):
    path = tmp_path / "sft.jsonl"
    write(path, {"id": "1", "image": "/missing", "question": "q", "answer": "a"})
    with pytest.raises(FileNotFoundError):
        load_sft(str(path))
