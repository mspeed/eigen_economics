"""HTTP with polite retries and an append-only raw archive.

Every successful download is written to data/raw/<source>/<series>/<UTC stamp>.<ext>
and never overwritten, so you accumulate data vintages for free (useful later
for point-in-time analysis). A fetch is skipped if the newest archived copy
is younger than `max_age_hours`, unless refresh=True.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

USER_AGENT = "eigen-economies/0.1 (personal research; python-requests)"


class FetchError(RuntimeError):
    pass


class Fetcher:
    def __init__(self, data_dir: Path, max_age_hours: float = 24, refresh: bool = False,
                 session: requests.Session | None = None, pause: float = 1.0):
        self.raw_dir = Path(data_dir) / "raw"
        self.max_age = max_age_hours * 3600
        self.refresh = refresh
        self.pause = pause
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self.stale: dict[str, str] = {}  # series_id -> why an old copy was used

    def _archive_dir(self, source: str, series_id: str) -> Path:
        d = self.raw_dir / source / series_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def latest_cached(self, source: str, series_id: str) -> Path | None:
        d = self._archive_dir(source, series_id)
        files = sorted(p for p in d.iterdir() if not p.name.endswith(".meta.json"))
        return files[-1] if files else None

    def get(self, source: str, series_id: str, url: str, params: dict | None = None,
            headers: dict | None = None, ext: str = "csv", retries: int = 4,
            force: bool = False) -> tuple[str, bool]:
        """Return (body, from_cache).

        Definitive failures (404, "no records", other 4xx such as a bad key) raise
        FetchError straight away and never fall back to the cache, so a broken key
        shows as FAILED instead of quietly serving old data. Only transient
        failures (network errors, 429, 5xx) fall back to the newest archived copy,
        and that is recorded in `self.stale` so the run can report it.
        """
        cached = self.latest_cached(source, series_id)
        if cached and not (self.refresh or force) and time.time() - cached.stat().st_mtime < self.max_age:
            return cached.read_text(encoding="utf-8"), True

        delay = 5.0
        last_err = ""
        for attempt in range(retries):
            try:
                r = self.session.get(url, params=params, headers=headers, timeout=120)
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200 and r.text.strip():
                    self._save(source, series_id, r.text, ext, r.url)
                    time.sleep(self.pause)
                    return r.text, False
                if r.status_code == 404 or "NoRecordsFound" in r.text[:500]:
                    raise FetchError(f"no data (HTTP {r.status_code}) for {r.url}")
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise FetchError(f"HTTP {r.status_code}: {r.text[:200]!r} — {r.url}")
                last_err = f"HTTP {r.status_code}"
                if attempt == retries - 1:
                    break
                wait = float(r.headers.get("Retry-After", delay))
                time.sleep(min(wait, 120))
                delay *= 2
                continue
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
        if cached:  # transient failure: an old copy beats nothing, but say so
            self.stale[series_id] = f"{last_err}; used copy from {cached.stem}"
            return cached.read_text(encoding="utf-8"), True
        raise FetchError(f"{last_err} — {url}")

    def _save(self, source: str, series_id: str, body: str, ext: str, url: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        d = self._archive_dir(source, series_id)
        (d / f"{stamp}.{ext}").write_text(body, encoding="utf-8")
        (d / f"{stamp}.meta.json").write_text(json.dumps({"url": url, "fetched_at": stamp}))
