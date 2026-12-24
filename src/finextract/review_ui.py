"""Browser UI for reviewing gold candidates. Runs only on this machine and makes no external calls.

    python -m finextract.review_ui               # opens http://127.0.0.1:8765
    python -m finextract.review_ui --conflicts   # only the rows listed in data/gold_conflicts.json

Progress autosaves to data/gold_progress.json. Submit writes data/gold.jsonl, data/gold_skipped.jsonl
and eval/ci_set.jsonl, in the same format as review_gold.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .config import load_config
from .review_gold import export_ci
from .schema import DIRECTIONS, EVENT_TYPES, validate_label
from .utils import read_json, read_jsonl, write_json, write_jsonl

PAGES = {
    "/": Path(__file__).with_name("review_ui.html"),
    "/conflicts": Path(__file__).with_name("review_conflicts.html"),
}
STATUSES = ("done", "skipped")


class Store:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.dir = Path(cfg["data"]["out_dir"])
        self.lock = threading.Lock()
        self.rows = read_jsonl(self.dir / "gold_candidates.jsonl")
        if not self.rows:
            raise SystemExit("No gold candidates: run `python -m finextract.data_prep split` first.")
        self.progress_path = self.dir / "gold_progress.json"
        if self.progress_path.exists():
            self.progress = read_json(self.progress_path)
        else:  # pick up anything already reviewed with review_gold
            self.progress = {r["id"]: {"status": "done", "label": r["label"]} for r in read_jsonl(self.dir / "gold.jsonl")}
            for r in read_jsonl(self.dir / "gold_skipped.jsonl"):
                self.progress[r["id"]] = {"status": "skipped", "label": None}

        self.conflicts_path = self.dir / "gold_conflicts.json"
        self.conflicts = read_json(self.conflicts_path) if self.conflicts_path.exists() else []

    def state(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "progress": self.progress,
            "conflicts": self.conflicts,
            "event_types": EVENT_TYPES,
            "directions": DIRECTIONS,
            "submitted": (self.dir / "gold.jsonl").exists(),
        }

    def save(self, body: dict[str, Any]) -> dict[str, Any]:
        if body["id"] not in {r["id"] for r in self.rows} or body["status"] not in STATUSES:
            raise ValueError("unknown row or status")
        label = validate_label(body["label"]) if body["status"] == "done" else None
        with self.lock:
            self.progress[body["id"]] = {"status": body["status"], "label": label}
            write_json(self.progress_path, self.progress)
        return self.progress[body["id"]]

    def decide(self, body: dict[str, Any]) -> dict[str, Any]:
        """Record the reviewer's choice for one conflicting field and apply it to the label."""
        c = next((c for c in self.conflicts if c["id"] == body["id"] and c["field"] == body["field"]), None)
        if c is None:
            raise ValueError("unknown conflict")
        with self.lock:
            entry = self.progress[c["id"]]
            entry["label"] = validate_label({**entry["label"], c["field"]: body["value"]})
            c.update(decided=True, value=entry["label"][c["field"]])
            write_json(self.progress_path, self.progress)
            write_json(self.conflicts_path, self.conflicts)
        return c

    def submit(self) -> dict[str, Any]:
        with self.lock:
            missing = [r["id"] for r in self.rows if r["id"] not in self.progress]
            if missing:
                raise ValueError(f"{len(missing)} rows are not reviewed yet")
            gold, skipped = [], []
            for r in self.rows:
                p = self.progress[r["id"]]
                if p["status"] == "skipped":
                    skipped.append({"id": r["id"]})
                else:
                    gold.append({"id": r["id"], "text": r["text"], "label": p["label"], "edited": p["label"] != r["label"]})
            if not gold:
                raise ValueError("every row is skipped")
            write_jsonl(self.dir / "gold.jsonl", gold)
            write_jsonl(self.dir / "gold_skipped.jsonl", skipped)
            export_ci(self.cfg)
        return {"gold": len(gold), "edited": sum(g["edited"] for g in gold), "skipped": len(skipped)}


def make_handler(store: Store) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self) -> None:
            if self.path in PAGES:
                self._send(200, PAGES[self.path].read_bytes(), "text/html")
            elif self.path == "/api/state":
                self._json(200, store.state())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            # Requiring JSON stops other websites from posting to this server through the browser.
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self._json(415, {"error": "JSON only"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/save":
                    self._json(200, store.save(body))
                elif self.path == "/api/decide":
                    self._json(200, store.decide(body))
                elif self.path == "/api/submit":
                    self._json(200, store.submit())
                else:
                    self._json(404, {"error": "not found"})
            except ValidationError as e:
                self._json(400, {"error": f"{e.errors()[0]['loc']}: {e.errors()[0]['msg']}"})
            except (ValueError, KeyError, TypeError) as e:
                self._json(400, {"error": str(e)})

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, reuse would let two copies share the port and overwrite each other


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--conflicts", action="store_true", help="open the page that shows only conflicting rows")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    store = Store(load_config(args.config))
    if args.conflicts and not store.conflicts:
        raise SystemExit(f"No conflicts listed in {store.conflicts_path}.")
    try:
        server = Server(("127.0.0.1", args.port), make_handler(store))
    except OSError:
        raise SystemExit(f"Port {args.port} is in use. Is the review page still running in another terminal? Stop it with Ctrl+C.") from None
    url = f"http://127.0.0.1:{args.port}" + ("/conflicts" if args.conflicts else "")
    print(f"Review page: {url}\nProgress saves automatically. Press Ctrl+C here to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Run the command again to continue.")


if __name__ == "__main__":
    main()
