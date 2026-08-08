from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from openai import AsyncOpenAI


async def main_async(args: argparse.Namespace) -> None:
    client = AsyncOpenAI(base_url=args.url, api_key="not-needed")
    async def request() -> int:
        result = await client.chat.completions.create(
            model=args.model, messages=[{"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens, temperature=0,
        )
        return result.usage.completion_tokens
    start = time.perf_counter()
    tokens = await asyncio.gather(*(request() for _ in range(args.requests)))
    elapsed = time.perf_counter() - start
    report = {"requests": args.requests, "generated_tokens": sum(tokens), "seconds": elapsed,
              "tokens_per_second": sum(tokens) / elapsed, "target_tokens_per_second": 180,
              "target_reached": sum(tokens) / elapsed >= 180}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="vlm-final")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prompt", default="Describe the purpose of vision-language models in detail.")
    parser.add_argument("--output", default="/var/tmp/vlm/reports/benchmark.json")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
