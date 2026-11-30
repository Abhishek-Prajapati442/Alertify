"""Shared async HTTP retry helper with backoff and structured logging."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger("hazardwatch.fetchers")


class UpstreamFetchError(Exception):
    """Raised when an upstream API fails after configured retries."""

    def __init__(self, source: str, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.source = source
        self.status_code = status_code


async def fetch_json_with_retry(
    client: httpx.AsyncClient,
    source: str,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 8.0,
    max_retries: int = 2,
) -> Any:
    """Perform an async GET request expecting JSON with exponential backoff retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 204:
                return {}
            if resp.status_code >= 500 or resp.status_code == 429:
                raise UpstreamFetchError(
                    source, f"HTTP {resp.status_code} from {source}", status_code=resp.status_code
                )
            if resp.status_code >= 400:
                raise UpstreamFetchError(
                    source,
                    f"HTTP {resp.status_code} from {source}: {resp.text[:200]}",
                    status_code=resp.status_code,
                )
            return resp.json()
        except (httpx.TimeoutException, httpx.TransportError, UpstreamFetchError) as exc:
            last_exc = exc
            # Do not retry client 4xx errors other than 429
            if isinstance(exc, UpstreamFetchError) and exc.status_code is not None:
                if 400 <= exc.status_code < 500 and exc.status_code != 429:
                    raise
            if attempt < max_retries:
                backoff = 0.35 * (2**attempt)
                logger.warning(
                    "Retrying %s (attempt %d/%d) after error: %s: %s",
                    source,
                    attempt + 1,
                    max_retries,
                    type(exc).__name__,
                    exc,
                )
                await asyncio.sleep(backoff)
        except Exception as exc:
            raise UpstreamFetchError(source, f"Unexpected error parsing {source}: {exc}") from exc

    raise UpstreamFetchError(source, f"{source} failed after retries: {last_exc}")


async def fetch_text_with_retry(
    client: httpx.AsyncClient,
    source: str,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 8.0,
    max_retries: int = 2,
) -> str:
    """Perform an async GET request expecting text/XML with exponential backoff retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code >= 500 or resp.status_code == 429:
                raise UpstreamFetchError(
                    source, f"HTTP {resp.status_code} from {source}", status_code=resp.status_code
                )
            if resp.status_code >= 400:
                raise UpstreamFetchError(
                    source, f"HTTP {resp.status_code} from {source}", status_code=resp.status_code
                )
            return resp.text
        except (httpx.TimeoutException, httpx.TransportError, UpstreamFetchError) as exc:
            last_exc = exc
            if isinstance(exc, UpstreamFetchError) and exc.status_code is not None:
                if 400 <= exc.status_code < 500 and exc.status_code != 429:
                    raise
            if attempt < max_retries:
                await asyncio.sleep(0.35 * (2**attempt))

    raise UpstreamFetchError(source, f"{source} failed after retries: {last_exc}")
