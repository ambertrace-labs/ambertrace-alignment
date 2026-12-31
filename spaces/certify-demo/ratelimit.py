"""In-process rate limiting for the certify-demo Space (abuse protection).

Gradio-free so CI can unit-test it. Two fixed windows must both pass: a per-key
window (keyed by a hashed visitor id) and a global ceiling that bounds total calls
to the paid external API regardless of how attackers spread across keys. On doubt we
deny — the protected resource costs money, so this fails closed, not open.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class _Window:
    count: int = 0
    reset_at: float = 0.0


@dataclass
class RateLimiter:
    """Fixed-window per-key + global limiter.

    Args:
        per_key_max: Max calls allowed per key within ``per_key_window_s``.
        per_key_window_s: Per-key window length, seconds.
        global_max: Max calls across all keys within ``global_window_s``.
        global_window_s: Global window length, seconds.
    """

    per_key_max: int = 8
    per_key_window_s: float = 60.0
    global_max: int = 150
    global_window_s: float = 60.0
    _now: Callable[[], float] = time.monotonic
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _keys: dict[str, _Window] = field(default_factory=dict)
    _global: _Window = field(default_factory=_Window)

    def check(self, key: str) -> tuple[bool, str]:
        """Record one attempt for ``key``; return ``(allowed, reason)``.

        ``reason`` is a user-facing message when denied, empty when allowed.
        """
        with self._lock:
            now = self._now()
            if now >= self._global.reset_at:
                self._global = _Window(0, now + self.global_window_s)
            if self._global.count >= self.global_max:
                return False, ("The demo is busy right now (global rate limit) — this protects a live "
                               "API. Please try again shortly.")
            w = self._keys.get(key)
            if w is None or now >= w.reset_at:
                w = _Window(0, now + self.per_key_window_s)
                self._keys[key] = w
            if w.count >= self.per_key_max:
                wait = max(1, int(w.reset_at - now))
                return False, (f"Rate limit reached ({self.per_key_max} per "
                               f"{int(self.per_key_window_s)}s). Try again in ~{wait}s.")
            w.count += 1
            self._global.count += 1
            if len(self._keys) > 5000:  # opportunistic GC of expired windows
                self._keys = {k: v for k, v in self._keys.items() if now < v.reset_at}
            return True, ""
