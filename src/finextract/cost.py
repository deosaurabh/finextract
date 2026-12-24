"""Unit economics: self-hosted GPU vs hosted API, at 1x / 10x / 100x volume.

    python -m finextract.cost --bench results/ft-fp16.bench.json --hosted-preds results/groq.preds.jsonl \
        --monthly-requests 300000

Model:
  GPU  : capacity per GPU = best throughput whose p95 meets the SLO (from bench.py).
         GPUs = max(min_gpus, ceil(peak_rps / capacity)); you pay for them all month whether busy or not.
  API  : linear - (in_tokens x in_price + out_tokens x out_price) per request.
  Break-even monthly volume = fixed GPU cost / API cost per request.
"""

from __future__ import annotations

import argparse
import math
from typing import Any, Optional

from .config import load_config
from .utils import mean, read_json, read_jsonl

HOURS_PER_MONTH = 730


def best_rps_under_slo(bench: dict[str, Any], slo_p95_s: float) -> Optional[float]:
    ok = [
        lvl["throughput_rps"]
        for lvl in bench["levels"]
        if lvl.get("latency_p95_s") is not None and lvl["latency_p95_s"] <= slo_p95_s and not lvl.get("errors")
    ]
    return max(ok) if ok else None


def gpu_plan(
    monthly_requests: float,
    rps_per_gpu: float,
    gpu_hourly: float,
    peak_to_avg: float = 3.0,
    min_gpus: int = 1,
) -> dict[str, float]:
    avg_rps = monthly_requests / (HOURS_PER_MONTH * 3600)
    peak_rps = avg_rps * peak_to_avg
    gpus = max(min_gpus, math.ceil(peak_rps / rps_per_gpu))
    monthly = gpus * gpu_hourly * HOURS_PER_MONTH
    return {
        "avg_rps": avg_rps,
        "peak_rps": peak_rps,
        "gpus": gpus,
        "monthly_usd": monthly,
        "cost_per_1k_usd": monthly / monthly_requests * 1000,
        "utilization": avg_rps / (gpus * rps_per_gpu),
    }


def api_cost_per_request(in_tokens: float, out_tokens: float, in_per_m: float, out_per_m: float) -> float:
    return (in_tokens * in_per_m + out_tokens * out_per_m) / 1e6


def break_even_requests(gpu_hourly: float, api_per_request: float, min_gpus: int = 1) -> float:
    return min_gpus * gpu_hourly * HOURS_PER_MONTH / api_per_request


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--hosted-preds", help="baseline predictions, for real token counts")
    ap.add_argument("--in-tokens", type=float, help="override mean input tokens per request")
    ap.add_argument("--out-tokens", type=float, help="override mean output tokens per request")
    ap.add_argument("--monthly-requests", type=float, default=300_000)
    ap.add_argument("--multipliers", default="1,10,100")
    ap.add_argument("--peak-to-avg", type=float, default=3.0)
    ap.add_argument("--slo-p95-ms", type=float)
    ap.add_argument("--config")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    bench = read_json(args.bench)
    gpu_hourly = float(bench.get("gpu_hourly_usd") or cfg["serving"]["gpu_hourly_usd"])
    slo = (args.slo_p95_ms or cfg["serving"]["slo_p95_ms"]) / 1000
    cap = best_rps_under_slo(bench, slo)
    if cap is None:
        raise SystemExit(f"No concurrency level met p95 <= {slo * 1000:.0f} ms; relax the SLO or optimise serving.")

    hosted = read_jsonl(args.hosted_preds) if args.hosted_preds else []
    tin = args.in_tokens or mean(r.get("input_tokens") for r in hosted)
    tout = args.out_tokens or mean(r.get("output_tokens") for r in hosted)
    if tin is None or tout is None:
        raise SystemExit("Need --hosted-preds or both --in-tokens and --out-tokens.")
    price = cfg["api_pricing"]
    api_req = api_cost_per_request(tin, tout, price["input_per_m"], price["output_per_m"])

    print(f"GPU capacity at p95 <= {slo * 1000:.0f} ms: {cap:.2f} req/s per GPU  (GPU ${gpu_hourly}/h)")
    print(f"API: {tin:.0f} in + {tout:.0f} out tokens -> ${api_req * 1000:.4f} per 1k requests")
    print(f"Break-even: {break_even_requests(gpu_hourly, api_req):,.0f} requests/month on one always-on GPU\n")
    print("| monthly requests | GPUs | GPU utilisation | GPU $/month | GPU $/1k | API $/month | API $/1k | cheaper |")
    print("|---|---|---|---|---|---|---|---|")
    for m in (float(x) for x in args.multipliers.split(",")):
        v = args.monthly_requests * m
        g = gpu_plan(v, cap, gpu_hourly, args.peak_to_avg)
        api_month = api_req * v
        cheaper = "GPU" if g["monthly_usd"] < api_month else "API"
        print(
            f"| {v:,.0f} | {g['gpus']} | {100 * g['utilization']:.0f}% | {g['monthly_usd']:,.0f} | "
            f"{g['cost_per_1k_usd']:.4f} | {api_month:,.0f} | {api_req * 1000:.4f} | {cheaper} |"
        )
    print("\nPrices are placeholders until you VERIFY them in configs/config.yaml.")


if __name__ == "__main__":
    main()
