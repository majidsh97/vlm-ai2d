from __future__ import annotations

import argparse
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from trl import DPOConfig, DPOTrainer

from vlm.config import load_config
from vlm.data.dataset import load_dpo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/dpo.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    fsdp = load_config("configs/training/fsdp.yaml")
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    cfg.pop("lora")
    model_name, adapter = cfg.pop("model_name"), cfg.pop("adapter_path")
    train_file, eval_file = cfg.pop("train_file"), cfg.pop("eval_file")
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype="auto")
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=DPOConfig(**cfg, **fsdp, remove_unused_columns=False),
        train_dataset=load_dpo(train_file),
        eval_dataset=load_dpo(eval_file),
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(str(output / "final"))
    processor.save_pretrained(str(output / "final"))


if __name__ == "__main__":
    main()
