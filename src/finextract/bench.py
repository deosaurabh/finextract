"""Load-test an OpenAI-compatible endpoint across concurrency levels (streaming, so TTFT is real).

    python -m finextract.bench --base-url http://localhost:8000/v1 --model finextract \
        --data data/gold.jsonl --label ft-fp16 --gpu-hourly-usd 0.35 --out results/ft-fp16.bench.json

cost_per_1k_usd assumes the GPU is busy at that level the whole hour; cost.py adds real utilisation.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import time
from typing import Any

from openai import AsyncOpenAI

from .prompts import build_messages
from .utils import percentile, read_jsonl, write_json


async def _one(client: AsyncOpenAI, model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft, usage, chunks = None, None, 0
    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
        stream_options={"include_usage": True},
    )
    async for ch in stream:
        if ch.choices and ch.choices[0].delta and ch.choices[0].delta.content:
            if ttft is None:
                ttft = time.perf_counter() - t0
            chunks += 1
        if getattr(ch, "usage", None):
            usage = ch.usage
    lat = time.perf_counter() - t0
    return {
        "latency_s": lat,
        "ttft_s": ttft if ttft is not None else lat,
        "output_tokens": usage.completion_tokens if usage else chunks,
        "input_tokens": usage.prompt_tokens if usage else 0,
    }


async def run_level(
    client: AsyncOpenAI, model: str, prompts: list[list[dict[str, str]]], concurrency: int, max_tokens: int, gpu_hourly: float
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def guarded(m: list[dict[str, str]]) -> dict[str, Any]:
        async with sem:
            try:
                return await _one(client, model, m, max_tokens)
            except Exception as e:
                return {"error": repr(e)}

    t0 = time.perf_counter()
    res = await asyncio.gather(*(guarded(m) for m in prompts))
    wall = time.perf_counter() - t0
    ok = [r for r in res if "error" not in r]
    rps = len(ok) / wall if wall else 0.0
    out_tok = sum(r["output_tokens"] for r in ok)
    return {
        "concurrency": concurrency,
        "requests": len(prompts),
        "errors": len(res) - len(ok),
        "wall_s": wall,
        "throughput_rps": rps,
        "output_tok_per_s": out_tok / wall if wall else 0.0,
        "latency_p50_s": percentile((r["latency_s"] for r in ok), 50),
        "latency_p95_s": percentile((r["latency_s"] for r in ok), 95),
        "ttft_p50_s": percentile((r["ttft_s"] for r in ok), 50),
        "ttft_p95_s": percentile((r["ttft_s"] for r in ok), 95),
        "mean_input_tokens": sum(r["input_tokens"] for r in ok) / len(ok) if ok else None,
        "mean_output_tokens": out_tok / len(ok) if ok else None,
        "cost_per_1k_usd": (gpu_hourly / 3600 / rps * 1000) if rps else None,
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    client = AsyncOpenAI(base_url=args.base_url, api_key="not-needed", timeout=300, max_retries=0)
    texts = [r["text"] for r in read_jsonl(args.data)]
    if not texts:
        raise SystemExit(f"No texts in {args.data}")
    for _ in range(3):  # warm-up: CUDA graphs, caches
        await _one(client, args.model, build_messages(texts[0]), args.max_tokens)
    levels = []
    for c in (int(x) for x in args.concurrency.split(",")):
        n = max(args.requests, 4 * c)
        prompts = [build_messages(t) for t in itertools.islice(itertools.cycle(texts), n)]
        lvl = await run_level(client, args.model, prompts, c, args.max_tokens, args.gpu_hourly_usd)
        levels.append(lvl)
        p95 = lvl["latency_p95_s"] or 0
        print(
            f"c={c:>3}  {lvl['throughput_rps']:7.2f} req/s  {lvl['output_tok_per_s']:8.1f} tok/s  "
            f"p95 {1000 * p95:6.0f} ms  errors {lvl['errors']}"
        )
    return {"label": args.label, "model": args.model, "gpu_hourly_usd": args.gpu_hourly_usd, "levels": levels}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="finextract")
    ap.add_argument("--data", required=True)
    ap.add_argument("--label", required=True, help="e.g. ft-fp16, ft-bnb4, base-fp16")
    ap.add_argument("--concurrency", default="1,4,8,16,32")
    ap.add_argument("--requests", type=int, default=64, help="requests per level (at least 4x concurrency)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--gpu-hourly-usd", type=float, default=0.35)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    result = asyncio.run(run(args))
    out = args.out or f"results/{args.label}.bench.json"
    write_json(out, result)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
