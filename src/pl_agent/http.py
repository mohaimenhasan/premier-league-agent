"""HTTP access with an on-disk TTL cache, retries and a polite rate limit.

Every response is stored with the time it was fetched so tools can report
exactly how fresh their data is.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from pl_agent import __version__

USER_AGENT = f"premier-league-agent/{__version__} (+https://github.com/mohaimenhasan/premier-league-agent)"


class FetchError(RuntimeError):
    pass


@dataclass
class Fetched:
    data: Any
    url: str
    fetched_at: datetime
    from_cache: bool

    @property
    def age_seconds(self) -> float:
        return (datetime.now(timezone.utc) - self.fetched_at).total_seconds()


class HttpCache:
    def __init__(
        self,
        cache_dir: Path,
        min_interval: float = 0.25,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ):
        self.dir = Path(cache_dir) / "http"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()
        self.client = client or httpx.Client(
            timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        )

    def _path(self, url: str) -> Path:
        return self.dir / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")

    def _read(self, url: str) -> Fetched | None:
        p = self._path(url)
        if not p.exists():
            return None
        try:
            blob = json.loads(p.read_text(encoding="utf-8"))
            return Fetched(blob["data"], url, datetime.fromisoformat(blob["fetched_at"]), True)
        except (ValueError, KeyError):
            return None

    def _write(self, f: Fetched) -> None:
        # A unique temporary name lets several threads refresh the same URL at once.
        p = self._path(f.url)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(
                json.dumps({"url": f.url, "fetched_at": f.fetched_at.isoformat(), "data": f.data}),
                encoding="utf-8",
            )
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)

    def get(self, url: str, ttl: float, allow_stale_on_error: bool = True) -> Fetched:
        cached = self._read(url)
        if cached and cached.age_seconds < ttl:
            return cached
        try:
            data = self._fetch(url)
        except FetchError:
            if cached and allow_stale_on_error:
                return cached
            raise
        f = Fetched(data, url, datetime.now(timezone.utc), False)
        try:
            self._write(f)
        except OSError:  # the cache is an optimisation; a failed write must not fail the request
            pass
        return f

    def _fetch(self, url: str, attempts: int = 4) -> Any:
        delay = 1.0
        last_err: Exception | None = None
        for _ in range(attempts):
            with self._lock:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                r = self.client.get(url)
            except httpx.HTTPError as e:
                last_err = e
            else:
                if r.status_code == 200:
                    try:
                        return r.json()
                    except ValueError as e:
                        raise FetchError(f"{url} returned non-JSON") from e
                if r.status_code in (404, 400):
                    raise FetchError(f"{url} -> HTTP {r.status_code}")
                last_err = FetchError(f"{url} -> HTTP {r.status_code}")
            time.sleep(delay)
            delay *= 2
        raise FetchError(f"{url} failed after {attempts} attempts: {last_err}")
