"""Polite HTTP for the scholarly APIs and open-access sources (pipeline steps 2-3; D15).

Every request of the resolution and fetch steps goes through :class:`HttpClient`:

* a descriptive, generic User-Agent and no personal data in any header. The only personal value
  ever sent is Unpaywall's required ``email`` query parameter; ``email``/``mailto`` parameters
  are never part of a cache key, a cached URL or a log line;
* a minimum interval between two requests to the same host (``fetch.rate_limits`` in
  ``configs/base.yaml``), so no API is hit faster than its documented polite rate;
* connect/read timeouts and a size cap per response;
* retries with exponential back-off on 429 / 5xx / connection errors (``Retry-After`` is
  honoured, capped at 60 s);
* a disk cache (default ``~/.vericite/cache/http/<host>/``) of 200 and 404/410 responses keyed by
  method, URL and the non-personal query parameters, so a dry run followed by the paid run, or
  re-checking a thesis, repeats no request. The cache holds open-access texts and API metadata
  only, never the draft (plan §8: copyright, local cache, no redistribution).

Failures never raise: a request that cannot be completed returns a :class:`Response` with
``status == 0`` and an ``error``, so the fetch chain simply moves on to its next source.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

DEFAULT_CACHE_DIR = Path("~/.vericite/cache/http").expanduser()
USER_AGENT = (
    "citation-support-checker/0.1 (open-access text retrieval for citation checking; python-httpx)"
)
PRIVATE_PARAMS = frozenset({"email", "mailto"})
CACHEABLE = (200, 404, 410)
RETRYABLE = (429, 500, 502, 503, 504)
DEFAULT_INTERVALS = {  # seconds between requests per host
    "api.crossref.org": 0.2,
    "api.openalex.org": 0.15,
    "api.semanticscholar.org": 1.1,  # unauthenticated shared pool
    "api.unpaywall.org": 0.1,
    "www.ebi.ac.uk": 0.1,
    "eutils.ncbi.nlm.nih.gov": 0.34,  # NCBI: 3 requests/s without a key
    "pmc.ncbi.nlm.nih.gov": 0.34,
    "arxiv.org": 1.0,
    "export.arxiv.org": 3.0,
}


@dataclass
class Response:
    status: int  # 0 = no HTTP response (connection error, timeout, too large)
    url: str  # without private parameters
    content: bytes = b""
    content_type: str = ""
    from_cache: bool = False
    error: str | None = None
    retry_after: str | None = None  # Retry-After header of a 429 / 503

    @property
    def ok(self) -> bool:
        return self.status == 200

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content)


def public_params(params: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """Query parameters minus the private ones, sorted (the cache key part)."""
    return sorted((k, str(v)) for k, v in (params or {}).items() if k not in PRIVATE_PARAMS)


def cache_key(method: str, url: str, params: Mapping[str, Any] | None) -> str:
    payload = json.dumps([method.upper(), url, public_params(params)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


class RateLimiter:
    """Minimum interval between requests per host (thread-safe)."""

    def __init__(
        self,
        intervals: Mapping[str, float] | None = None,
        default: float = 0.2,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.intervals = dict(DEFAULT_INTERVALS if intervals is None else intervals)
        self.default = default
        self.clock = clock
        self.sleep = sleep
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, host: str) -> None:
        with self._lock:
            gap = self.intervals.get(host, self.default)
            last = self._last.get(host)
            now = self.clock()
            if last is not None and now - last < gap:
                self.sleep(gap - (now - last))
                now = self.clock()
            self._last[host] = now


class HttpClient:
    """GET with rate limiting, retries and a disk cache (``cache_dir=None``: no disk cache)."""

    def __init__(
        self,
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        *,
        transport: httpx.BaseTransport | None = None,
        limiter: RateLimiter | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        max_retries: int = 3,
        max_bytes: int = 40_000_000,
        sleep: Callable[[float], None] = time.sleep,
        user_agent: str = USER_AGENT,
    ):
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
        self.limiter = limiter or RateLimiter(sleep=sleep)
        self.max_retries = max_retries
        self.max_bytes = max_bytes
        self.sleep = sleep
        self.n_requests = 0  # network requests actually sent (cache hits excluded)
        self._client = httpx.Client(
            transport=transport,
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **kw) -> HttpClient:
        f = cfg.get("fetch", {}) or {}
        limiter = None
        if "rate_limits" in f:
            limiter = RateLimiter(
                {**DEFAULT_INTERVALS, **f["rate_limits"]},
                sleep=kw.get("sleep", time.sleep),
            )
        return cls(
            kw.pop("cache_dir", f.get("http_cache", DEFAULT_CACHE_DIR)),
            limiter=limiter,
            connect_timeout=float(f.get("connect_timeout", 10)),
            read_timeout=float(f.get("read_timeout", 30)),
            max_retries=int(f.get("max_retries", 3)),
            max_bytes=int(float(f.get("max_mb", 40)) * 1_000_000),
            **kw,
        )

    # -- cache ----------------------------------------------------------------------------------

    def _paths(self, url: str, key: str) -> tuple[Path, Path] | None:
        if self.cache_dir is None:
            return None
        host = urlsplit(url).netloc or "local"
        d = self.cache_dir / host / key[:2]
        return d / f"{key}.json", d / f"{key}.body"

    def _read_cache(self, url: str, key: str) -> Response | None:
        paths = self._paths(url, key)
        if paths is None or not paths[0].exists() or not paths[1].exists():
            return None
        try:
            meta = json.loads(paths[0].read_text())
            return Response(
                status=int(meta["status"]),
                url=meta["url"],
                content=paths[1].read_bytes(),
                content_type=meta.get("content_type", ""),
                from_cache=True,
            )
        except (OSError, ValueError, KeyError):
            return None

    def _write_cache(self, key: str, resp: Response) -> None:
        paths = self._paths(resp.url, key)
        if paths is None:
            return
        meta_path, body_path = paths
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        body_path.write_bytes(resp.content)
        meta = {"status": resp.status, "url": resp.url, "content_type": resp.content_type}
        meta_path.write_text(json.dumps(meta))

    # -- requests -------------------------------------------------------------------------------

    def get(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        accept: str | None = None,
        use_cache: bool = True,
    ) -> Response:
        """GET ``url``; cached responses are returned without any network request."""
        shown = str(httpx.URL(url, params=public_params(params))) if params else url
        key = cache_key("GET", url, params)
        if use_cache:
            hit = self._read_cache(shown, key)
            if hit is not None:
                return hit
        host = urlsplit(url).netloc
        headers = {"Accept": accept} if accept else {}
        error = None
        for attempt in range(1, self.max_retries + 1):
            self.limiter.wait(host)
            self.n_requests += 1
            try:
                resp = self._send(url, params, headers, shown)
            except httpx.HTTPError as e:
                error = f"{type(e).__name__}"
                if attempt < self.max_retries:
                    self.sleep(min(60.0, 2.0**attempt))
                continue
            if resp.status in RETRYABLE and attempt < self.max_retries:
                error = f"HTTP {resp.status}"
                self.sleep(_retry_after(resp, attempt))
                continue
            if resp.status in CACHEABLE and use_cache:
                self._write_cache(key, resp)
            return resp
        return Response(status=0, url=shown, error=error or "failed")

    def _send(
        self, url: str, params: Mapping[str, Any] | None, headers: dict[str, str], shown: str
    ) -> Response:
        with self._client.stream("GET", url, params=params, headers=headers) as r:
            chunks, size = [], 0
            for chunk in r.iter_bytes():
                size += len(chunk)
                if size > self.max_bytes:
                    return Response(status=0, url=shown, error="response too large")
                chunks.append(chunk)
            return Response(
                status=r.status_code,
                url=shown,
                content=b"".join(chunks),
                content_type=r.headers.get("content-type", ""),
                retry_after=r.headers.get("retry-after"),
            )

    def close(self) -> None:
        self._client.close()


def _retry_after(resp: Response, attempt: int) -> float:
    raw = resp.retry_after
    try:
        return min(60.0, max(0.0, float(raw))) if raw else min(60.0, 2.0**attempt)
    except ValueError:
        return min(60.0, 2.0**attempt)
