from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from vlm.config import load_config
from vlm.data.dataset import load_sft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/sft.yaml")
    parser.add_argument("--no-fsdp", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    fsdp = {} if args.no_fsdp else load_config("configs/training/fsdp.yaml")
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    lora = cfg.pop("lora")
    model_name = cfg.pop("model_name")
    train_file, eval_file = cfg.pop("train_file"), cfg.pop("eval_file")
    load_in_4bit = cfg.pop("load_in_4bit", False)
    completion_only = cfg.pop("completion_only_loss", False)
    min_pixels = cfg.pop("min_pixels", 256 * 28 * 28)
    max_pixels = cfg.pop("max_pixels", 1280 * 28 * 28)
    processor = AutoProcessor.from_pretrained(
        model_name, min_pixels=min_pixels, max_pixels=max_pixels, cache_dir="/var/tmp/vlm/cache"
    )
    model = model_name
    if load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            quantization_config=quantization,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            cache_dir="/var/tmp/vlm/cache",
        )
    training_args = SFTConfig(
        **cfg, **fsdp, remove_unused_columns=False, dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=load_sft(train_file, completion_only=completion_only),
        eval_dataset=load_sft(eval_file, completion_only=completion_only),
        processing_class=processor,
        peft_config=LoraConfig(
            r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"], task_type="CAUSAL_LM",
        ),
    )
    trainer.train()
    trainer.save_model(str(output / "final"))
    processor.save_pretrained(str(output / "final"))


if __name__ == "__main__":
    main()
