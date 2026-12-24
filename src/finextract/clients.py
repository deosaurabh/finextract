"""One OpenAI-compatible client for Groq, Gemini, OpenRouter, vLLM and llama.cpp server."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from .config import provider_cfg

_RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)


@dataclass
class Completion:
    text: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    mean_logprob: Optional[float]


def _retry_after(err: Exception) -> Optional[float]:
    if isinstance(err, APIStatusError) and err.response is not None:
        val = err.response.headers.get("retry-after")
        try:
            return min(float(val), 120.0) if val else None
        except ValueError:
            return None
    return None


class LLM:
    def __init__(
        self,
        cfg: dict[str, Any],
        provider: str,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        min_interval_s: Optional[float] = None,
    ):
        p = provider_cfg(cfg, provider)
        self.provider = provider
        self.model = model or p["model"]
        self.params: dict[str, Any] = dict(p.get("params") or {})
        self.max_tokens_floor: Optional[int] = p.get("max_tokens")
        self.min_interval = float(p.get("min_interval_s", 0.0) if min_interval_s is None else min_interval_s)
        api_key = os.environ.get(p.get("api_key_env", ""), "") or "not-needed"
        self.client = OpenAI(
            base_url=base_url or p["base_url"],
            api_key=api_key,
            max_retries=0,
            timeout=float(p.get("timeout_s", 60)),
        )
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _throttle(self) -> None:
        """Space requests at least min_interval apart, across threads (free-tier RPM limits)."""
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 200,
        temperature: float = 0.0,
        logprobs: bool = False,
        retries: int = 6,
    ) -> Completion:
        if self.max_tokens_floor:
            max_tokens = max(max_tokens, int(self.max_tokens_floor))
        kwargs: dict[str, Any] = dict(
            model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature, **self.params
        )
        if logprobs:
            kwargs["logprobs"] = True
        delay = 2.0
        for attempt in range(retries + 1):
            self._throttle()
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except _RETRYABLE as e:
                if attempt == retries:
                    raise
                time.sleep(_retry_after(e) or delay)
                delay = min(delay * 2, 60.0)
                continue
            latency = time.perf_counter() - t0
            choice = resp.choices[0]
            mlp = None
            lp = getattr(choice, "logprobs", None)
            if lp is not None and getattr(lp, "content", None):
                vals = [t.logprob for t in lp.content if t.logprob is not None]
                mlp = sum(vals) / len(vals) if vals else None
            usage = resp.usage
            return Completion(
                text=choice.message.content or "",
                latency_s=latency,
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                mean_logprob=mlp,
            )
        raise RuntimeError("unreachable")
