"""Polite HTTP fetcher: robots.txt, per-host delay, conditional GET, size cap."""
from __future__ import annotations

import logging
import time
import urllib.robotparser
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

USER_AGENT = "MedAssistKB/0.1 (curated medical knowledge base; low-volume)"
MAX_BYTES = 30 * 1024 * 1024


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int
    content: bytes = b""
    content_type: str = ""
    etag: str | None = None
    last_modified: str | None = None
    not_modified: bool = False
    blocked_by_robots: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and (self.not_modified or 200 <= self.status < 300)


class Fetcher:
    def __init__(self, delay_s: float = 2.0, timeout_s: float = 30.0, user_agent: str = USER_AGENT):
        self.delay_s = delay_s
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Language": "en"})
        self.user_agent = user_agent
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._last_hit: dict[str, float] = {}

    def allowed(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.session.get(f"{base}/robots.txt", timeout=self.timeout_s)
                if r.status_code >= 400:
                    rp = None  # no robots.txt → allowed
                else:
                    rp.parse(r.text.splitlines())
            except requests.RequestException as exc:
                log.warning("robots.txt unavailable for %s: %s", base, exc)
                rp = None
            self._robots[base] = rp
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(self.user_agent, url)

    def _throttle(self, host: str) -> None:
        wait = self.delay_s - (time.monotonic() - self._last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.monotonic()

    def get(self, url: str, etag: str | None = None, last_modified: str | None = None) -> FetchResult:
        if not self.allowed(url):
            return FetchResult(url, url, 0, blocked_by_robots=True, error="disallowed by robots.txt")
        self._throttle(urlparse(url).netloc)
        headers = {}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
        try:
            r = self.session.get(url, headers=headers, timeout=self.timeout_s, stream=True, allow_redirects=True)
            if r.status_code == 304:
                return FetchResult(url, r.url, 304, not_modified=True, etag=etag, last_modified=last_modified)
            body = r.raw.read(MAX_BYTES + 1, decode_content=True)
            if len(body) > MAX_BYTES:
                return FetchResult(url, r.url, r.status_code, error="response too large")
            res = FetchResult(
                url, r.url, r.status_code, content=body,
                content_type=r.headers.get("Content-Type", "").split(";")[0].strip().lower(),
                etag=r.headers.get("ETag"), last_modified=r.headers.get("Last-Modified"),
            )
            if r.status_code >= 400:
                res.error = f"HTTP {r.status_code}"
            return res
        except requests.RequestException as exc:
            return FetchResult(url, url, 0, error=str(exc))
