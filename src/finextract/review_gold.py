"""Human review of gold candidates in the terminal. Your corrections are the ground truth.

    python -m finextract.review_gold               # Enter = accept, e = edit, s = skip, q = quit (resumable)
    python -m finextract.review_gold --export-ci   # write eval/ci_set.jsonl for the CI gate

The share of drafts you had to edit is worth reporting: it measures the teacher (often also the baseline).
Beware anchoring - read the text before the draft.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .config import load_config
from .schema import DIRECTIONS, EVENT_TYPES, FIELDS, validate_label
from .utils import append_jsonl, read_jsonl, write_jsonl

CHOICES = {"event_type": EVENT_TYPES, "direction": DIRECTIONS}


def edit_label(label: dict[str, Any]) -> dict[str, Any]:
    cur = dict(label)
    while True:
        for f in FIELDS:
            hint = f" [{'/'.join(CHOICES[f])}]" if f in CHOICES else " ('null' to clear)"
            val = input(f"  {f} = {cur.get(f)!r}{hint}: ").strip()
            if val:
                cur[f] = None if val.lower() == "null" else val
        try:
            return validate_label(cur)
        except ValidationError as e:
            print(f"  invalid: {e.errors()[0]['loc']} {e.errors()[0]['msg']} - edit again")


def review(cfg: dict[str, Any]) -> None:
    d = Path(cfg["data"]["out_dir"])
    cands = read_jsonl(d / "gold_candidates.jsonl")
    if not cands:
        raise SystemExit("No gold candidates: run `python -m finextract.data_prep split` first.")
    seen = {r["id"] for r in read_jsonl(d / "gold.jsonl")} | {r["id"] for r in read_jsonl(d / "gold_skipped.jsonl")}
    todo = [c for c in cands if c["id"] not in seen]
    edited = sum(1 for r in read_jsonl(d / "gold.jsonl") if r.get("edited"))
    print(f"{len(seen)} reviewed, {len(todo)} to go.\n")
    for i, c in enumerate(todo, 1):
        print("=" * 78)
        print(f"[{i}/{len(todo)}] {c['text']}\n")
        print("  draft: " + json.dumps(c["label"], ensure_ascii=False))
        cmd = input("  Enter=accept  e=edit  s=skip  q=quit > ").strip().lower()
        if cmd == "q":
            break
        if cmd == "s":
            append_jsonl(d / "gold_skipped.jsonl", {"id": c["id"]})
            continue
        label, was_edited = c["label"], False
        if cmd == "e":
            new = edit_label(c["label"])
            was_edited = new != c["label"]
            label = new
        edited += was_edited
        append_jsonl(d / "gold.jsonl", {"id": c["id"], "text": c["text"], "label": label, "edited": was_edited})
    total = len(read_jsonl(d / "gold.jsonl"))
    if total:
        print(f"\ngold: {total} reviewed, {edited} edited ({100 * edited / total:.0f}% of teacher drafts needed fixes)")


def export_ci(cfg: dict[str, Any]) -> None:
    gold = read_jsonl(Path(cfg["data"]["out_dir"]) / "gold.jsonl")
    if not gold:
        raise SystemExit("No reviewed gold yet.")
    rng = random.Random(cfg["data"]["seed"])
    rng.shuffle(gold)
    ci = [{"id": r["id"], "text": r["text"], "label": r["label"]} for r in gold[: cfg["data"]["n_ci"]]]
    write_jsonl("eval/ci_set.jsonl", ci)
    print(f"wrote {len(ci)} examples to eval/ci_set.jsonl - commit it")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--export-ci", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    export_ci(cfg) if args.export_ci else review(cfg)


if __name__ == "__main__":
    main()
