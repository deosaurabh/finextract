"""One prompt for teacher, baseline and student, so the comparison is like for like."""

from __future__ import annotations

import json
from typing import Any

from .schema import DIRECTIONS, EVENT_TYPES, FIELDS

SYSTEM_PROMPT = f"""You extract structured facts from short financial news text.
Return ONLY a JSON object with exactly these keys:
- company: the main company the text is about, as written (null if none)
- ticker: its stock ticker without "$" (null if not stated in the text)
- event_type: one of {", ".join(EVENT_TYPES)}
- direction: one of {", ".join(DIRECTIONS)} - the likely effect for the company's investors (for macro news, for the market)
- amount: the single most important money amount or percentage, exactly as written, e.g. "$2.3B" or "12%" (null if none)

event_type guide: earnings = reported results; guidance = company outlook; analyst_rating = upgrades, downgrades, price targets;
mna = mergers, acquisitions, stakes, spin-offs; dividend_buyback = dividends and share repurchases;
management_change = executives and board; legal_regulatory = lawsuits, probes, fines, approvals;
macro = rates, inflation, economy, central banks; product = launches, contracts, partnerships;
market_move = price moves with no other stated cause; other = anything else.
Never invent facts that are not in the text."""


def build_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def build_batch_messages(texts: list[str]) -> list[dict[str, str]]:
    """Teacher-only: label several texts in one request to stretch free-tier requests-per-day quotas."""
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))
    instruction = (
        f"\n\nYou will receive {len(texts)} numbered texts. Apply the rules above to each one independently. "
        'Return ONLY a JSON object of the form {"items": [{"i": 1, ...keys above...}, ...]} with exactly one item '
        "per text, in the same order."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT + instruction},
        {"role": "user", "content": numbered},
    ]


def target_json(label: dict[str, Any]) -> str:
    return json.dumps({f: label.get(f) for f in FIELDS}, ensure_ascii=False)


def training_example(text: str, label: dict[str, Any]) -> dict[str, Any]:
    return {"messages": build_messages(text) + [{"role": "assistant", "content": target_json(label)}]}
