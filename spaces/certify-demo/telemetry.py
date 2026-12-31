"""Tier-1 pseudonymous engagement logging for the certify-demo Space.

Logs aggregate usage events — feature usage, verdict, referrer, a *salted hash* of the
visitor IP (never the IP), UA family — to a private HF dataset via ``CommitScheduler``.
No inputs or personal data are stored. Gradio-free; degrades to a no-op when no write
token is configured, so the Space still runs. See the privacy notice in the UI/README.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_ID = "AmberTraceLabs/certify-demo-events"


def visitor_hash(ip: str | None) -> str:
    """Salted, truncated hash of an IP for unique-visitor counts — never the IP itself.

    Returns ``"unknown"`` when ``AT_TELEMETRY_SALT`` is unset: an unsalted 48-bit hash of
    an IP over the IPv4 space is brute-force reversible, so we refuse to emit one rather
    than break the "never the raw IP" promise. Set the salt (a Space secret) to enable
    unique-visitor counting.
    """
    salt = os.environ.get("AT_TELEMETRY_SALT")
    if not salt or not ip:
        return "unknown"
    return hashlib.sha256(f"{salt}|{ip}".encode()).hexdigest()[:12]


def ua_family(user_agent: str | None) -> str:
    """Coarse user-agent bucket (browser family or bot), not the full UA string."""
    if not user_agent:
        return "unknown"
    ua = user_agent.lower()
    if any(b in ua for b in ("bot", "spider", "crawl", "curl", "python", "wget", "httpx")):
        return "bot"
    for fam in ("edg", "chrome", "safari", "firefox"):
        if fam in ua:
            return {"edg": "edge"}.get(fam, fam)
    return "other"


def build_event(
    *, event: str, mode: str, example: str | None, claimed: str | None,
    verdict: str | None, decision: str | None, ip: str | None,
    user_agent: str | None, referer: str | None, latency_ms: int | None = None,
) -> dict[str, Any]:
    """Assemble one pseudonymous engagement event (no raw IP, no applicant inputs)."""
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "mode": mode,
        "example": example or "custom",
        "claimed": claimed,
        "verdict": verdict,
        "decision": decision,
        "visitor": visitor_hash(ip),
        "ua": ua_family(user_agent),
        "referer": (referer or "")[:200],
        "latency_ms": latency_ms,
    }


class EventLog:
    """Append-only engagement logger that commits to a private HF dataset.

    Enabled only when a write token (``HF_TOKEN``) is present; otherwise ``log`` is a
    no-op so the Space runs without telemetry. Call :meth:`log` with a ``build_event``
    dict.
    """

    def __init__(self, folder: str = "/tmp/certify-events", every_min: int = 5) -> None:
        self._scheduler = None
        self._path: Path | None = None
        token = os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN")
        if not token:
            return
        try:
            from huggingface_hub import CommitScheduler
            fp = Path(folder)
            fp.mkdir(parents=True, exist_ok=True)
            self._path = fp / "events.jsonl"
            self._scheduler = CommitScheduler(
                repo_id=DATASET_ID, repo_type="dataset", folder_path=str(fp),
                path_in_repo="data", every=every_min, token=token,
                private=True, squash_history=False,
            )
        except Exception:  # noqa: BLE001 — telemetry must never break the app
            self._scheduler = None
            self._path = None

    @property
    def enabled(self) -> bool:
        return self._path is not None and self._scheduler is not None

    def log(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            with self._scheduler.lock:  # type: ignore[union-attr]
                with open(self._path, "a") as fh:  # type: ignore[arg-type]
                    fh.write(json.dumps(event) + "\n")
        except Exception:  # noqa: BLE001 — never propagate a logging failure
            pass
