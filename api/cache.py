"""In-memory TTL cache and simple per-IP sliding-window rate limiter."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any, Deque, Optional


class TTLCache:
    """Bounded async-safe in-memory TTL cache."""

    def __init__(self, ttl_seconds: int = 600, max_size: int = 512) -> None:
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.max_size = max(16, int(max_size))
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        async with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    async def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else max(1, int(ttl_seconds))
        expires_at = time.monotonic() + ttl
        async with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    async def clear(self) -> None:
        async with self._lock:
            self._store.clear()


class SlidingWindowRateLimiter:
    """Simple per-IP sliding window rate limiter (requests per 60 seconds)."""

    def __init__(self, max_requests_per_minute: int = 60) -> None:
        self.max_requests = max(1, int(max_requests_per_minute))
        self.window_seconds = 60.0
        self._hits: dict[str, Deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        async with self._lock:
            dq = self._hits[client_ip]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            return True
