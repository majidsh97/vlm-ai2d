from __future__ import annotations

import argparse
import base64
import io

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from vlm.config import read_jsonl, write_jsonl


def load_model(base: str, adapter: str | None, load_in_4bit: bool = False):
    quantization = None
    if load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, device_map="auto", quantization_config=quantization,
        cache_dir="/var/tmp/vlm/cache",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


@torch.inference_mode()
def answer(model, processor, image: Image.Image, question: str, max_new_tokens: int) -> str:
    conversation = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": question}
    ]}]
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = generated[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--candidate-adapter", required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()
    rows = read_jsonl(args.input)[: args.limit]
    processor = AutoProcessor.from_pretrained(args.base)
    base_model = load_model(args.base, None, args.load_in_4bit)
    base_answers = []
    for row in rows:
        image = Image.open(row["image"]).convert("RGB")
        base_answers.append(answer(base_model, processor, image, row["question"], args.max_new_tokens))
    del base_model
    torch.cuda.empty_cache()
    candidate = load_model(args.base, args.candidate_adapter, args.load_in_4bit)
    output = []
    for row, base_answer in zip(rows, base_answers):
        image = Image.open(row["image"]).convert("RGB")
        output.append({"id": row["id"], "image": data_url(image), "question": row["question"],
                       "base_answer": base_answer,
                       "candidate_answer": answer(candidate, processor, image, row["question"], args.max_new_tokens)})
        write_jsonl(args.output, output)


if __name__ == "__main__":
    main()
