"""Web search for the blog writer: Tavily behind one function, with a daily cap (AD-13).

Every failure returns no sources, so the blog is still written. Search results are untrusted web text.
"""
from __future__ import annotations

import logging

import requests

from core.config import Settings
from core.guard import Quota

logger = logging.getLogger("hub.blog")

URL = "https://api.tavily.com/search"
_QUOTA: Quota | None = None


def _quota(settings: Settings) -> Quota:
    global _QUOTA
    if _QUOTA is None:
        _QUOTA = Quota(settings.tavily_daily_cap)
    return _QUOTA


def _one_line(value, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def search(queries: list[str], settings: Settings, *, news: bool = False, post=requests.post, quota: Quota | None = None) -> list[dict]:
    """Up to `blog_max_queries` searches; returns unique {title, url, snippet, published} results.

    For news, Tavily limits results to the last week itself (`time_range`), so none are dropped
    just because a result carries no date.
    """
    if not settings.tavily_api_key:
        return []
    quota = quota or _quota(settings)
    found: dict[str, dict] = {}
    for query in [q for q in queries if q and q.strip()][: settings.blog_max_queries]:
        if not quota.try_take():
            break
        body = {"query": query[:300], "max_results": 5, "search_depth": "basic"}
        if news:
            body.update(topic="news", time_range="week")
        try:
            response = post(URL, json=body, headers={"Authorization": f"Bearer {settings.tavily_api_key}"}, timeout=15)
            response.raise_for_status()
            results = response.json().get("results") or []
        except Exception as exc:  # log the type only: no key, no visitor text
            logger.warning("search failed: %s", type(exc).__name__)
            continue
        for item in results:
            url = str(item.get("url") or "")
            if url.startswith(("https://", "http://")) and url not in found:
                found[url] = {
                    "title": _one_line(item.get("title"), 150) or url,
                    "url": url,
                    "snippet": _one_line(item.get("content"), 400),
                    "published": _one_line(item.get("published_date"), 40),
                }
    return list(found.values())[:10]
