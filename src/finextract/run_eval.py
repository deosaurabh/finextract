"""Run any model (hosted API, vLLM, llama.cpp) over a labelled set, save predictions, score them.

    python -m finextract.run_eval --provider groq  --data data/gold.jsonl --out results/groq.preds.jsonl --concurrency 1
    python -m finextract.run_eval --provider local --data data/gold.jsonl --out results/ft-fp16.preds.jsonl --logprobs
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .clients import LLM
from .config import load_config
from .metrics import score
from .prompts import build_messages
from .report import format_metrics
from .schema import parse_output
from .utils import read_jsonl, write_json, write_jsonl


def predict_one(llm: LLM, ex: dict[str, Any], logprobs: bool, max_tokens: int) -> dict[str, Any]:
    base = {"id": ex["id"], "text": ex["text"], "gold": ex["label"]}
    try:
        c = llm.complete(build_messages(ex["text"]), max_tokens=max_tokens, logprobs=logprobs)
    except Exception as e:  # an outage still counts as a failure: the gate must be conservative
        return {**base, "pred": None, "raw": None, "json_ok": False, "schema_ok": False, "error": repr(e)}
    pred, json_ok, schema_ok = parse_output(c.text)
    return {
        **base,
        "pred": pred,
        "raw": c.text,
        "json_ok": json_ok,
        "schema_ok": schema_ok,
        "latency_s": c.latency_s,
        "input_tokens": c.input_tokens,
        "output_tokens": c.output_tokens,
        "mean_logprob": c.mean_logprob,
    }


def default_metrics_path(out: str | Path) -> Path:
    p = Path(out)
    stem = p.name[: -len(".preds.jsonl")] if p.name.endswith(".preds.jsonl") else p.stem
    return p.with_name(stem + ".metrics.json")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", required=True)
    ap.add_argument("--data", required=True, help="JSONL with id, text, label")
    ap.add_argument("--out", required=True, help="predictions JSONL (name it <run>.preds.jsonl)")
    ap.add_argument("--metrics-out")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--logprobs", action="store_true", help="request token logprobs (vLLM, llama.cpp)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--config")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    llm = LLM(cfg, args.provider, model=args.model, base_url=args.base_url)
    data = read_jsonl(args.data)[: args.limit or None]
    if not data:
        sys.exit(f"No examples in {args.data}")
    print(f"eval: {len(data)} examples, {llm.provider}:{llm.model}, concurrency {args.concurrency}", file=sys.stderr)

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for i, rec in enumerate(pool.map(lambda ex: predict_one(llm, ex, args.logprobs, args.max_tokens), data), 1):
            records.append(rec)
            if i % 10 == 0 or i == len(data):
                print(f"  {i}/{len(data)}", file=sys.stderr)

    write_jsonl(args.out, records)
    m = score(records)
    m.update(provider=llm.provider, model=llm.model, data=str(args.data))
    mpath = Path(args.metrics_out) if args.metrics_out else default_metrics_path(args.out)
    write_json(mpath, m)
    print(format_metrics(m))
    print(f"-> {args.out}\n-> {mpath}")


if __name__ == "__main__":
    main()
