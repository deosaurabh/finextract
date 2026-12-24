"""The extraction contract. Gold labels, teacher drafts and model outputs all validate against it."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

EventType = Literal[
    "earnings",
    "guidance",
    "analyst_rating",
    "mna",
    "dividend_buyback",
    "management_change",
    "legal_regulatory",
    "macro",
    "product",
    "market_move",
    "other",
]
Direction = Literal["positive", "negative", "neutral"]

EVENT_TYPES: tuple[str, ...] = get_args(EventType)
DIRECTIONS: tuple[str, ...] = get_args(Direction)
FIELDS: tuple[str, ...] = ("company", "ticker", "event_type", "direction", "amount")


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company: Optional[str] = None
    ticker: Optional[str] = None
    event_type: EventType
    direction: Direction
    amount: Optional[str] = None


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    """Return the first JSON object in raw text (tolerates code fences and chatter around it)."""
    s = _FENCE.sub("", (raw or "").strip()).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def _coerce(obj: dict[str, Any]) -> dict[str, Any]:
    """Harmless normalisation before strict validation (case, '$' on tickers, numbers as strings)."""
    out = dict(obj)
    for k in ("event_type", "direction"):
        if isinstance(out.get(k), str):
            out[k] = out[k].strip().lower()
    for k in ("company", "ticker", "amount"):
        v = out.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = str(v)
        elif isinstance(v, str) and not v.strip():
            out[k] = None
    if isinstance(out.get("ticker"), str):
        out["ticker"] = out["ticker"].strip().lstrip("$").upper() or None
    return out


def validate_label(obj: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a clean label dict; raises ValidationError."""
    return Extraction.model_validate(_coerce(obj)).model_dump()


def parse_batch_output(raw: str, n: int) -> list[Optional[dict[str, Any]]]:
    """Parse a batched teacher reply into n labels (None where an item is missing or invalid)."""
    obj = extract_json_object(raw)
    items = obj.get("items") if isinstance(obj, dict) else None
    out: list[Optional[dict[str, Any]]] = [None] * n
    if not isinstance(items, list):
        return out
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        idx = item.pop("i", pos + 1)
        try:
            idx = int(idx) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < n and out[idx] is None:
            try:
                out[idx] = validate_label(item)
            except ValidationError:
                pass
    return out


def parse_output(raw: str) -> tuple[Optional[dict[str, Any]], bool, bool]:
    """Parse model text -> (label or None, json_ok, schema_ok).

    Scoring is strict: an output that fails the schema counts as no prediction,
    because in production it would be rejected or escalated.
    """
    obj = extract_json_object(raw)
    if obj is None:
        return None, False, False
    try:
        return validate_label(obj), True, True
    except ValidationError:
        return None, True, False
