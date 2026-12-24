"""Build the dataset: pool -> teacher drafts -> held-out gold candidates + train/val -> push to HF Hub.

    python -m finextract.data_prep pool            # sample + clean + dedupe public texts
    python -m finextract.data_prep label           # teacher drafts labels (resumable, rate-limited)
    python -m finextract.data_prep split           # gold candidates (held out) + train/val chat files
    python -m finextract.review_gold               # YOU fix the gold labels (separate script)
    python -m finextract.data_prep relabel         # after a prompt change: redo train/val labels only
    python -m finextract.data_prep push --repo you/finextract-data   # private HF dataset for Kaggle
"""

from __future__ import annotations

import argparse
import collections
import csv
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from openai import RateLimitError

from .clients import LLM
from .config import load_config
from .prompts import build_batch_messages, build_messages, training_example
from .schema import parse_batch_output, parse_output
from .utils import append_jsonl, read_jsonl, write_jsonl

_URL = re.compile(r"https?://\S+")


def clean_text(t: str) -> str:
    return " ".join(_URL.sub("", str(t)).split())


def dedupe_key(t: str) -> str:
    """Near-duplicate key: headlines often repeat with a different link or punctuation."""
    return " ".join(re.sub(r"[^a-z0-9$ ]", " ", t.lower()).split())


def _paths(cfg: dict[str, Any]) -> dict[str, Path]:
    d = Path(cfg["data"]["out_dir"])
    return {
        "pool": d / "pool.jsonl",
        "drafts": d / "drafts.jsonl",
        "relabels": d / "relabels.jsonl",
        "gold_candidates": d / "gold_candidates.jsonl",
        "gold": d / "gold.jsonl",
        "train": d / "train.jsonl",
        "val": d / "val.jsonl",
    }


def _load_texts(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    d = cfg["data"]
    col = args.text_column or d["text_column"]
    if args.input_file:
        p = Path(args.input_file)
        if p.suffix == ".csv":
            with p.open(encoding="utf-8", newline="") as f:
                return [row[col] for row in csv.DictReader(f)]
        return [r[col] for r in read_jsonl(p)]
    from datasets import load_dataset  # lazy: heavy import

    ds = load_dataset(d["hf_dataset"], split=d["split"])
    return list(ds[col])


def cmd_pool(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    d = cfg["data"]
    seen: set[str] = set()
    texts: list[str] = []
    for raw in _load_texts(args, cfg):
        t = clean_text(raw)
        if not (d["min_chars"] <= len(t) <= d["max_chars"]):
            continue
        k = dedupe_key(t)
        if k in seen:
            continue
        seen.add(k)
        texts.append(t)
    rng = random.Random(d["seed"])
    rng.shuffle(texts)
    texts = texts[: args.n or d["n_pool"]]
    rows = [{"id": f"ex{i:05d}", "text": t} for i, t in enumerate(texts)]
    write_jsonl(_paths(cfg)["pool"], rows)
    print(f"pool: {len(rows)} unique texts -> {_paths(cfg)['pool']}")


def label_rows(args: argparse.Namespace, cfg: dict[str, Any], rows: list[dict[str, Any]], out: Path) -> None:
    """Teacher labels for rows not yet in out, appended as they arrive."""
    done = {r["id"] for r in read_jsonl(out)}
    todo = [r for r in rows if r["id"] not in done][: args.limit or None]
    teacher = LLM(cfg, args.provider or cfg["teacher"], model=args.model)
    bs = max(1, args.batch_size)
    print(f"label: {len(done)} done, {len(todo)} to go, teacher={teacher.provider}:{teacher.model}, batch {bs}")
    ok = n = 0
    for start in range(0, len(todo), bs):
        chunk = todo[start : start + bs]
        try:
            if bs == 1:
                c = teacher.complete(build_messages(chunk[0]["text"]), max_tokens=200)
                labels = [parse_output(c.text)[0]]
            else:
                c = teacher.complete(build_batch_messages([r["text"] for r in chunk]), max_tokens=400 * len(chunk))
                labels = parse_batch_output(c.text, len(chunk))
        except RateLimitError as e:
            print(f"\nRate limit persists after retries ({str(e)[:160]}).")
            print(f"{n} labelled this run. Re-run later to resume.")
            break
        except Exception as e:  # keep going; record the failure
            for row in chunk:
                append_jsonl(out, {**row, "label": None, "raw": None, "error": repr(e)})
            n += len(chunk)
            continue
        for row, label in zip(chunk, labels):
            append_jsonl(out, {**row, "label": label, "raw": c.text if bs == 1 else None})
            ok += label is not None
        n += len(chunk)
        print(f"  {n}/{len(todo)}  valid so far {ok}/{n}")
    print(f"label: finished run, {ok} valid drafts added -> {out}")


def cmd_label(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    paths = _paths(cfg)
    pool = read_jsonl(paths["pool"])
    if not pool:
        sys.exit("No pool yet: run `python -m finextract.data_prep pool` first.")
    label_rows(args, cfg, pool, paths["drafts"])


def cmd_relabel(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    """Relabel the existing train/val rows with the current prompt. Gold and split membership never change."""
    paths = _paths(cfg)
    texts = {r["id"]: r["text"] for r in read_jsonl(paths["pool"])}
    split = {k: [r["id"] for r in read_jsonl(paths[k])] for k in ("val", "train")}
    rows = [{"id": i, "text": texts[i]} for ids in split.values() for i in ids]
    label_rows(args, cfg, rows, paths["relabels"])
    labels = {r["id"]: r["label"] for r in read_jsonl(paths["relabels"])}
    missing = [r["id"] for r in rows if r["id"] not in labels]
    if missing:
        sys.exit(f"{len(missing)} rows still to relabel; train/val unchanged. Re-run later to finish.")
    for k, ids in split.items():
        backup = paths[k].with_suffix(".v1.jsonl")
        if not backup.exists():
            shutil.copy(paths[k], backup)
        kept = [i for i in ids if labels[i]]
        write_jsonl(paths[k], ({"id": i, **training_example(texts[i], labels[i])} for i in kept))
        print(f"relabel: {k} rewritten with {len(kept)} rows ({len(ids) - len(kept)} invalid dropped), old file in {backup}")


def cmd_split(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    d, paths = cfg["data"], _paths(cfg)
    rows = [r for r in read_jsonl(paths["drafts"]) if r.get("label")]
    if len(rows) < d["n_gold"] + 100:
        print(f"warning: only {len(rows)} valid drafts; aim for at least {d['n_gold'] + 300}.")
    rng = random.Random(d["seed"])
    rng.shuffle(rows)
    gold, rest = rows[: d["n_gold"]], rows[d["n_gold"] :]
    n_val = max(1, int(len(rest) * d["val_frac"]))
    val, train = rest[:n_val], rest[n_val:]
    write_jsonl(paths["gold_candidates"], ({"id": r["id"], "text": r["text"], "label": r["label"]} for r in gold))
    write_jsonl(paths["train"], ({"id": r["id"], **training_example(r["text"], r["label"])} for r in train))
    write_jsonl(paths["val"], ({"id": r["id"], **training_example(r["text"], r["label"])} for r in val))
    print(f"split: gold candidates {len(gold)}, train {len(train)}, val {len(val)}")
    for name, part in (("train", train), ("gold", gold)):
        counts = collections.Counter(r["label"]["event_type"] for r in part)
        print(f"  {name} event_type: " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))


def cmd_push(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    from huggingface_hub import HfApi

    paths = _paths(cfg)
    for k in ("train", "val", "gold"):
        if not paths[k].exists():
            sys.exit(f"Missing {paths[k]}; run split and review_gold first.")
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    for k in ("train", "val", "gold"):
        api.upload_file(path_or_fileobj=str(paths[k]), path_in_repo=paths[k].name, repo_id=args.repo, repo_type="dataset")
    print(f"push: uploaded train/val/gold to https://huggingface.co/datasets/{args.repo} (private)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--input-file", help="local .csv or .jsonl instead of the HF dataset")
    p.add_argument("--text-column")
    p.add_argument("--n", type=int)
    p = sub.add_parser("label")
    p.add_argument("--provider", help="override the teacher provider")
    p.add_argument("--model", help="override the teacher model")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=10, help="texts per request (stretches requests-per-day quotas)")
    p = sub.add_parser("relabel")
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=10)
    sub.add_parser("split")
    p = sub.add_parser("push")
    p.add_argument("--repo", required=True, help="e.g. your-hf-user/finextract-data")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"pool": cmd_pool, "label": cmd_label, "relabel": cmd_relabel, "split": cmd_split, "push": cmd_push}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
