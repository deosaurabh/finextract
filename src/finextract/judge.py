"""LLM judge for string-equivalence disputes only ("Alphabet" vs "Google", "2.3bn" vs "$2,300M").

Exact-match scoring stays the headline number. The judge produces a second, lenient score and a list
of every flip, so you can audit a sample by hand - a judge is a model too and needs its own check.

    python -m finextract.judge --preds results/ft-fp16.preds.jsonl
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from .clients import LLM
from .config import load_config
from .metrics import norm_value, score
from .utils import read_jsonl, write_json, write_jsonl

JUDGED_FIELDS = ("company", "amount")
PROMPT = """Source text: {text}

Field: {field}
Value A: {a}
Value B: {b}

In the context of the source text, do A and B refer to the same {field}? Answer with one word: yes or no."""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--provider", help="override the judge provider")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    judge = LLM(cfg, args.provider or cfg["judge"])
    records = read_jsonl(args.preds)
    lenient, flips, calls = copy.deepcopy(records), [], 0
    for rec in lenient:
        pred = rec.get("pred")
        if not pred:
            continue
        for f in JUDGED_FIELDS:
            g, p = rec["gold"].get(f), pred.get(f)
            if g is None or p is None or norm_value(f, g) == norm_value(f, p):
                continue
            calls += 1
            msg = PROMPT.format(text=rec["text"], field=f, a=g, b=p)
            ans = judge.complete([{"role": "user", "content": msg}], max_tokens=5).text.strip().lower()
            if ans.startswith("yes"):
                pred[f] = g
                flips.append({"id": rec["id"], "field": f, "gold": g, "pred": p, "text": rec["text"]})
    strict, loose = score(records), score(lenient)
    out = Path(args.preds)
    base = out.name.replace(".preds.jsonl", "")
    write_jsonl(out.with_name(base + ".judge_flips.jsonl"), flips)
    write_json(out.with_name(base + ".judged.metrics.json"), loose)
    print(f"judge calls {calls}, flips {len(flips)}")
    print(f"micro F1 strict {strict['micro_f1']:.3f} -> lenient {loose['micro_f1']:.3f}")
    print(f"Audit a sample of {out.with_name(base + '.judge_flips.jsonl')} by hand and report judge precision.")


if __name__ == "__main__":
    main()
