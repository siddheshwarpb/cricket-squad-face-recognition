"""Player news service: Google News RSS (safe XML parsing), SQLite TTL cache, and visibly dated JSON fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Tuple
from urllib.parse import quote_plus

import defusedxml.ElementTree as ET
import httpx
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import NewsCache, Player
from app.schemas.api import NewsItemOut

logger = get_logger(__name__)

FALLBACK_DATE = "2026-03-01"


def _build_fallback_news(player: Player) -> List[NewsItemOut]:
    """Visibly dated static fallback links when live RSS/News API is unreachable."""
    q = quote_plus(player.name)
    source_link = player.source_url or f"https://www.espncricinfo.com/search?q={q}"
    return [
        NewsItemOut(
            headline=f"{player.name} — Career Profile, Format Statistics & Milestones (Offline Archive)",
            source="ESPNcricinfo Archive (Dated Fallback)",
            published_at=FALLBACK_DATE,
            url=source_link,
            is_fallback=True,
        ),
        NewsItemOut(
            headline=f"BCCI Official Indian Cricket Team Updates & Fixtures — {player.name}",
            source="BCCI Portal (Dated Fallback)",
            published_at=FALLBACK_DATE,
            url="https://www.bcci.tv/players",
            is_fallback=True,
        ),
    ]


async def get_player_news(db: Session, player: Player) -> Tuple[List[NewsItemOut], str]:
    """Return cached, live RSS, or visibly dated fallback news headlines (headline/source/date/url only)."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=settings.news_cache_ttl_seconds)

    cached = (
        db.query(NewsCache)
        .filter(NewsCache.player_id == player.id)
        .order_by(NewsCache.id.asc())
        .all()
    )
    if cached:
        fetched_at = cached[0].fetched_at
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        if fetched_at >= cutoff and not cached[0].is_fallback:
            return (
                [
                    NewsItemOut(
                        headline=c.headline,
                        source=c.source,
                        published_at=c.published_at,
                        url=c.url,
                        is_fallback=c.is_fallback,
                    )
                    for c in cached
                ],
                "cached_live",
            )

    # Fetch live Google News RSS feed (permitted public RSS, no full articles stored)
    rss_url = f"https://news.google.com/rss/search?q={quote_plus(player.name + ' cricket India')}&hl=en-IN&gl=IN&ceid=IN:en"
    live_items: List[NewsItemOut] = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(6.0, connect=3.0), follow_redirects=True) as client:
            resp = await client.get(rss_url, headers={"User-Agent": "PavilionAI/1.0"})
            if resp.status_code == 200 and resp.text:
                root = ET.fromstring(resp.text)
                for item in root.findall("./channel/item")[:6]:
                    title_el = item.find("title")
                    link_el = item.find("link")
                    pub_el = item.find("pubDate")
                    src_el = item.find("source")
                    if title_el is None or link_el is None:
                        continue
                    headline = (title_el.text or "").strip()
                    url = (link_el.text or "").strip()
                    source = (src_el.text or "Google News RSS").strip() if src_el is not None else "Google News RSS"
                    pub_date = (pub_el.text or now.strftime("%Y-%m-%d")).strip()
                    # Clean Google News trailing " - Source" suffix if duplicated
                    if f" - {source}" in headline:
                        headline = headline.rsplit(f" - {source}", 1)[0].strip()
                    if headline and url.startswith(("http://", "https://")):
                        live_items.append(
                            NewsItemOut(
                                headline=headline[:500],
                                source=source[:120],
                                published_at=pub_date[:60],
                                url=url[:1000],
                                is_fallback=False,
                            )
                        )
    except Exception as exc:
        logger.warning("RSS news fetch failed for %s: %s", player.slug, exc)

    if live_items:
        db.query(NewsCache).filter(NewsCache.player_id == player.id).delete()
        for it in live_items:
            db.add(
                NewsCache(
                    player_id=player.id,
                    headline=it.headline,
                    source=it.source,
                    published_at=it.published_at,
                    url=it.url,
                    is_fallback=False,
                    fetched_at=now,
                )
            )
        db.commit()
        return live_items, "live_rss"

    # Fallback: visibly dated offline links
    fallback_items = _build_fallback_news(player)
    return fallback_items, f"offline_fallback (dated {FALLBACK_DATE})"
