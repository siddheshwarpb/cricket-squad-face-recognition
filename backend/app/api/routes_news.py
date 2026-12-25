"""Player news and scoreboard ticker endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.models import Player, PlayerRecord, get_db
from app.schemas.api import PlayerNewsResponse, TickerItem, TickerResponse
from app.services.news_service import get_player_news

router = APIRouter(prefix="/api", tags=["News & Ticker"])


@router.get("/players/{slug}/news", response_model=PlayerNewsResponse)
async def get_player_news_endpoint(slug: str, db: Session = Depends(get_db)):
    player = db.query(Player).filter(Player.slug == slug).first()
    if not player:
        raise HTTPException(status_code=404, detail=f"Player '{slug}' not found.")

    items, cache_status = await get_player_news(db, player)
    return PlayerNewsResponse(
        slug=player.slug,
        player_name=player.name,
        cache_status=cache_status,
        as_of_note="Headlines sourced via RSS (cached) with visibly dated fallback when offline.",
        items=items,
    )


@router.get("/ticker", response_model=TickerResponse)
def get_ticker(db: Session = Depends(get_db)):
    """Return sourced records and milestones for the broadcast scoreboard ticker."""
    rows = (
        db.query(PlayerRecord, Player)
        .join(Player, PlayerRecord.player_id == Player.id)
        .order_by(Player.is_core_15.desc(), PlayerRecord.id.asc())
        .limit(20)
        .all()
    )
    items = [
        TickerItem(
            id=f"rec-{rec.id}",
            category=f"{rec.format_name} RECORD",
            text=f"{player.name}: {rec.title} ({rec.year}) — {rec.detail}",
            source=f"Verified as of {rec.as_of}",
        )
        for rec, player in rows
    ]
    if not items:
        items.append(
            TickerItem(
                id="sys-1",
                category="THIRD UMPIRE",
                text="PAVILION AI — Open-Set Facial Identification & Player Analytics Studio (Academic ML Demo)",
                source="Local Engine",
            )
        )
    return TickerResponse(items=items)
