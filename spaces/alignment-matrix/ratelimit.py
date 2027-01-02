"""In-process rate limiting for the Quick Certify tab (abuse protection).

Gradio-free so CI can unit-test it. Two fixed windows must both pass: a per-key window (keyed by a
hashed visitor id) and a global ceiling that bounds total GPU model-loads regardless of how
attackers spread across keys. On doubt we deny — shared ZeroGPU compute is finite, so this fails
closed. (The visitor's own ZeroGPU quota is the primary limit; this is a secondary guard.)

Adapted from spaces/certify-demo/ratelimit.py (Space deploys are self-contained).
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
        per_key_max: Max certifies allowed per key within ``per_key_window_s``.
        per_key_window_s: Per-key window length, seconds.
        global_max: Max certifies across all keys within ``global_window_s``.
        global_window_s: Global window length, seconds.
    """

    per_key_max: int = 4
    per_key_window_s: float = 300.0
    global_max: int = 40
    global_window_s: float = 300.0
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
                return False, ("Quick Certify is busy right now (global limit) — this protects shared "
                               "GPU compute. Please try again shortly.")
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
