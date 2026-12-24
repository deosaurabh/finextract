from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load configs/config.yaml (or FINEXTRACT_CONFIG) and the .env file, if present."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    p = Path(path or os.environ.get("FINEXTRACT_CONFIG", DEFAULT_CONFIG))
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def provider_cfg(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    try:
        return cfg["providers"][name]
    except KeyError:
        known = ", ".join(cfg.get("providers", {}))
        raise SystemExit(f"Unknown provider '{name}'. Known providers: {known}") from None
