#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the trained PEFT adapter and model card")
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo, e.g. username/model-name")
    parser.add_argument("--adapter", default="/var/tmp/vlm/outputs/ai2d-full-sft/final")
    parser.add_argument("--model-card", default="docs/MODEL_CARD.md")
    parser.add_argument("--public", action="store_true", help="Create a public repo; private is the default")
    args = parser.parse_args()

    adapter = Path(args.adapter)
    card = Path(args.model_card)
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing adapter weights under {adapter}")
    if not card.is_file():
        raise FileNotFoundError(f"Missing model card: {card}")

    api = HfApi()
    account = api.whoami()["name"]
    if args.repo_id.split("/", 1)[0] != account:
        raise ValueError(f"Authenticated as {account}; refusing to publish to {args.repo_id}")
    # Existing repositories retain their current visibility. New repositories
    # are private unless --public is explicitly requested.
    api.create_repo(args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(adapter),
        commit_message="Upload AI2D QLoRA adapter",
        ignore_patterns=["README.md", "training_args.bin"],
    )
    api.upload_file(
        repo_id=args.repo_id,
        repo_type="model",
        path_or_fileobj=str(card),
        path_in_repo="README.md",
        commit_message="Add training and evaluation results",
    )
    print(f"Published https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
