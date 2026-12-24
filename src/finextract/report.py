"""Print metrics files side by side as a Markdown table.

    python -m finextract.report results/*.metrics.json
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Any

from .utils import read_json


def _f(v: Any, pct: bool = False, ms: bool = False) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{100 * v:.1f}%"
    if ms:
        return f"{1000 * v:.0f}"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def format_metrics(m: dict[str, Any]) -> str:
    lines = [
        f"n={m['n']}  errors={m.get('n_errors', 0)}",
        f"JSON valid {_f(m['json_valid_rate'], pct=True)}  schema valid {_f(m['schema_valid_rate'], pct=True)}",
        f"micro P/R/F1 {_f(m['micro_precision'])} / {_f(m['micro_recall'])} / {_f(m['micro_f1'])}"
        f"  exact match {_f(m['exact_match'], pct=True)}",
        "field F1: " + "  ".join(f"{k}={v:.3f}" for k, v in m["field_f1"].items()),
        f"latency p50 {_f(m['latency_p50_s'], ms=True)} ms  p95 {_f(m['latency_p95_s'], ms=True)} ms"
        f"  tokens in/out {_f(m['mean_input_tokens'])} / {_f(m['mean_output_tokens'])}",
    ]
    return "\n".join(lines)


def compare_table(paths: list[str]) -> str:
    head = "| run | n | schema valid | micro F1 | exact match | event F1 | p50 ms | p95 ms |"
    rows = [head, "|" + "---|" * 8]
    for p in paths:
        m = read_json(p)
        name = Path(p).name.replace(".metrics.json", "")
        rows.append(
            f"| {name} | {m['n']} | {_f(m['schema_valid_rate'], pct=True)} | {_f(m['micro_f1'])} | "
            f"{_f(m['exact_match'], pct=True)} | {_f(m['field_f1']['event_type'])} | "
            f"{_f(m['latency_p50_s'], ms=True)} | {_f(m['latency_p95_s'], ms=True)} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="metrics JSON files (globs allowed)")
    args = ap.parse_args(argv)
    paths = sorted({p for pat in args.paths for p in (glob.glob(pat) or [pat])})
    print(compare_table(paths))


if __name__ == "__main__":
    main()
