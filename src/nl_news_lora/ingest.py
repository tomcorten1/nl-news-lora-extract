from __future__ import annotations

import email.utils
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml
from feedparser import parse as feedparse

from nl_news_lora.db import connect, init_db, insert_item
from nl_news_lora.settings import settings


def _parse_feeds_config(path: Path) -> list[dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    feeds = raw.get("feeds") or []
    return list(feeds)


def _published_iso(entry) -> str | None:
    if getattr(entry, "published_parsed", None):
        try:
            t = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
            return t.isoformat()
        except (TypeError, ValueError):
            pass
    if getattr(entry, "published", None):
        try:
            dt = email.utils.parsedate_to_datetime(entry.published)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def run_ingest(
    *,
    feeds_yaml: Path | None = None,
    db_path: Path | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, int]:
    """
    Fetch all configured feeds, insert new items.
    Returns (inserted_count, skipped_duplicate_count approximate from attempts).
    """
    root = settings.project_root
    cfg = feeds_yaml or (root / settings.feeds_config)
    db = db_path or (root / settings.database_path)
    if not cfg.is_file():
        raise FileNotFoundError(f"Feeds config not found: {cfg}")

    feeds = _parse_feeds_config(cfg)
    if not feeds:
        raise ValueError("No feeds in config")

    conn = connect(db)
    init_db(conn)
    inserted = 0
    seen_urls: set[str] = set()

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        for feed in feeds:
            name = str(feed.get("name", "unknown"))
            url = str(feed.get("url", "")).strip()
            if not url:
                continue
            resp = client.get(url, headers={"User-Agent": "nl-news-lora/0.1 (research)"})
            resp.raise_for_status()
            parsed = feedparse(resp.text)
            fetched_at = datetime.now(timezone.utc).isoformat()
            for entry in parsed.entries:
                link = (entry.get("link") or "").strip()
                if not link or link in seen_urls:
                    continue
                seen_urls.add(link)
                title = (entry.get("title") or "").strip() or "(geen titel)"
                summary = (entry.get("summary") or entry.get("description") or "").strip()
                pub = _published_iso(entry)
                if insert_item(
                    conn,
                    url=link,
                    title=title,
                    summary=summary,
                    published_at=pub,
                    source_feed=name,
                    fetched_at=fetched_at,
                ):
                    inserted += 1

    conn.close()
    return inserted, len(seen_urls) - inserted
