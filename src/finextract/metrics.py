"""Field-level scoring. Deterministic first; the LLM judge (judge.py) only settles string disputes."""

from __future__ import annotations

import html
import re
from typing import Any, Iterable

from .schema import FIELDS
from .utils import mean, percentile

_SUFFIX = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|group|holdings?|sa|ag|nv|the)\b"
)
_UNITS = [
    (r"\btrillions?\b|\btn\b", "t"),
    (r"\bbillions?\b|\bbn\b", "b"),
    (r"\bmillions?\b|\bmn\b|\bmm\b", "m"),
    (r"\bthousands?\b", "k"),
    (r"\bpercent\b|\bpct\b", "%"),
    (r"\busd\b|\bus\$|\bdollars?\b|\$", ""),
]
_NULLS = {"", "null", "none", "n/a", "na"}


def norm_value(field: str, v: Any) -> str | None:
    """Normalise a value so trivially different spellings compare equal."""
    if v is None:
        return None
    s = html.unescape(str(v)).strip()
    if s.lower() in _NULLS:
        return None
    if field == "ticker":
        s = s.lstrip("$").upper().split(":")[-1]  # "NASDAQ:AAPL" -> "AAPL"
        return s or None
    if field in ("event_type", "direction"):
        return s.lower()
    s = s.lower()
    if field == "amount":
        for pat, rep in _UNITS:
            s = re.sub(pat, rep, s)
        return re.sub(r"[\s,]", "", s).lstrip("+") or None
    s = re.sub(r"[^\w\s&]", " ", s)
    s = _SUFFIX.sub(" ", s)
    return " ".join(s.split()) or None


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def score(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Score prediction records: {"gold": {...}, "pred": {...} | None, "json_ok", "schema_ok", ...}."""
    records = list(records)
    n = len(records)
    counts = {f: {"tp": 0, "fp": 0, "fn": 0, "correct": 0} for f in FIELDS}
    exact = 0
    for r in records:
        gold, pred = r["gold"], r.get("pred") or {}
        all_ok = True
        for f in FIELDS:
            g, p = norm_value(f, gold.get(f)), norm_value(f, pred.get(f))
            c = counts[f]
            if g == p:
                c["correct"] += 1
                if g is not None:
                    c["tp"] += 1
            else:
                all_ok = False
                if p is not None:
                    c["fp"] += 1
                if g is not None:
                    c["fn"] += 1
        exact += all_ok

    tp = sum(c["tp"] for c in counts.values())
    fp = sum(c["fp"] for c in counts.values())
    fn = sum(c["fn"] for c in counts.values())
    p, rcl, f1 = _prf(tp, fp, fn)
    safe = max(n, 1)
    return {
        "n": n,
        "n_errors": sum(1 for r in records if r.get("error")),
        "json_valid_rate": sum(bool(r.get("json_ok")) for r in records) / safe,
        "schema_valid_rate": sum(bool(r.get("schema_ok")) for r in records) / safe,
        "micro_precision": p,
        "micro_recall": rcl,
        "micro_f1": f1,
        "exact_match": exact / safe,
        "field_f1": {f: _prf(c["tp"], c["fp"], c["fn"])[2] for f, c in counts.items()},
        "field_accuracy": {f: c["correct"] / safe for f, c in counts.items()},
        "latency_p50_s": percentile((r.get("latency_s") for r in records), 50),
        "latency_p95_s": percentile((r.get("latency_s") for r in records), 95),
        "mean_input_tokens": mean(r.get("input_tokens") for r in records),
        "mean_output_tokens": mean(r.get("output_tokens") for r in records),
    }
