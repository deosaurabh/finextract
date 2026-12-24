"""Offline router simulation: answer with the tuned model, escalate to the hosted API when unsure.

Escalate if the local output fails the schema, or its mean token logprob is below a threshold.
Sweeps thresholds and reports quality vs escalation rate vs blended cost.

    python -m finextract.router --local results/ft-fp16.preds.jsonl --hosted results/groq.preds.jsonl \
        --local-cost-per-1k 0.05
"""

from __future__ import annotations

import argparse
from typing import Any, Optional

from .config import load_config
from .cost import api_cost_per_request
from .metrics import score
from .utils import percentile, read_jsonl


def should_escalate(local: dict[str, Any], threshold: Optional[float]) -> bool:
    if not local.get("schema_ok"):
        return True
    lp = local.get("mean_logprob")
    return threshold is not None and lp is not None and lp < threshold


def simulate(
    local: list[dict[str, Any]],
    hosted_by_id: dict[str, dict[str, Any]],
    threshold: Optional[float],
    local_cost_per_req: float,
    in_per_m: float,
    out_per_m: float,
) -> dict[str, Any]:
    blended, escalated, cost = [], 0, 0.0
    for rec in local:
        cost += local_cost_per_req  # the local model always runs first
        h = hosted_by_id.get(rec["id"])
        if h is not None and should_escalate(rec, threshold):
            escalated += 1
            blended.append(h)
            cost += api_cost_per_request(h.get("input_tokens") or 0, h.get("output_tokens") or 0, in_per_m, out_per_m)
        else:
            blended.append(rec)
    m = score(blended)
    n = max(len(local), 1)
    return {
        "threshold": threshold,
        "escalation_rate": escalated / n,
        "micro_f1": m["micro_f1"],
        "exact_match": m["exact_match"],
        "cost_per_1k_usd": cost / n * 1000,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", required=True, help="tuned-model predictions with --logprobs")
    ap.add_argument("--hosted", required=True, help="hosted-baseline predictions on the same set")
    ap.add_argument("--local-cost-per-1k", type=float, required=True, help="from cost.py at your target volume")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    price = cfg["api_pricing"]
    local, hosted = read_jsonl(args.local), read_jsonl(args.hosted)
    hosted_by_id = {r["id"]: r for r in hosted}
    lps = [r["mean_logprob"] for r in local if r.get("mean_logprob") is not None]
    if not lps:
        print("note: no logprobs in local preds (re-run run_eval with --logprobs); only the schema rule applies.")
    thresholds: list[Optional[float]] = [None] + sorted({percentile(lps, q) for q in range(10, 100, 10)} if lps else set())

    local_only = score(local)
    hosted_only = score(hosted)
    api_only_cost = sum(
        api_cost_per_request(r.get("input_tokens") or 0, r.get("output_tokens") or 0, price["input_per_m"], price["output_per_m"])
        for r in hosted
    ) / max(len(hosted), 1) * 1000
    print("| policy | escalated | micro F1 | exact match | $/1k |")
    print("|---|---|---|---|---|")
    print(f"| local only | 0% | {local_only['micro_f1']:.3f} | {100 * local_only['exact_match']:.1f}% | {args.local_cost_per_1k:.4f} |")
    for t in thresholds:
        r = simulate(local, hosted_by_id, t, args.local_cost_per_1k / 1000, price["input_per_m"], price["output_per_m"])
        name = "schema fail only" if t is None else f"logprob < {t:.3f}"
        print(
            f"| {name} | {100 * r['escalation_rate']:.0f}% | {r['micro_f1']:.3f} | "
            f"{100 * r['exact_match']:.1f}% | {r['cost_per_1k_usd']:.4f} |"
        )
    print(f"| hosted only | 100% | {hosted_only['micro_f1']:.3f} | {100 * hosted_only['exact_match']:.1f}% | {api_only_cost:.4f} |")


if __name__ == "__main__":
    main()
