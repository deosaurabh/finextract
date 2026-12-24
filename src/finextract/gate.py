"""Regression gate: exit 1 if any metric crosses its threshold. Used by CI.

    python -m finextract.gate --metrics results/ci.metrics.json --thresholds eval/thresholds.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import yaml

from .utils import read_json


def get_path(d: dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for k in dotted.split("."):
        cur = cur[k]
    return cur


def check(metrics: dict[str, Any], thresholds: dict[str, Any]) -> list[tuple[str, Any, str, float, bool]]:
    rows = []
    for op, limits in (("min", thresholds.get("min") or {}), ("max", thresholds.get("max") or {})):
        for name, limit in limits.items():
            try:
                val = get_path(metrics, name)
            except (KeyError, TypeError):
                rows.append((name, None, op, limit, False))
                continue
            ok = val is not None and (val >= limit if op == "min" else val <= limit)
            rows.append((name, val, op, limit, ok))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--thresholds", default="eval/thresholds.yaml")
    args = ap.parse_args(argv)
    with open(args.thresholds, encoding="utf-8") as f:
        rows = check(read_json(args.metrics), yaml.safe_load(f) or {})
    lines = ["| metric | value | rule | result |", "|---|---|---|---|"]
    for name, val, op, limit, ok in rows:
        shown = "missing" if val is None else f"{val:.3f}"
        sign = ">=" if op == "min" else "<="
        lines.append(f"| {name} | {shown} | {sign} {limit} | {'pass' if ok else 'FAIL'} |")
    table = "\n".join(lines)
    print(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("## Eval gate\n\n" + table + "\n")
    failed = [r for r in rows if not r[4]]
    if failed:
        print(f"\nGate FAILED on {len(failed)} metric(s).")
        sys.exit(1)
    print("\nGate passed.")


if __name__ == "__main__":
    main()
