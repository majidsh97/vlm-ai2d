#!/usr/bin/env python3
import argparse
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="Qwen/Qwen2-VL-7B-Instruct")
parser.add_argument("--adapter", default="/var/tmp/vlm/outputs/dpo/final")
parser.add_argument("--output", default="/var/tmp/vlm/outputs/final-model")
args = parser.parse_args()
Path(args.output).mkdir(parents=True, exist_ok=True)
model = AutoModelForImageTextToText.from_pretrained(args.base, torch_dtype="auto")
model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.save_pretrained(args.output, safe_serialization=True)
AutoProcessor.from_pretrained(args.base).save_pretrained(args.output)
