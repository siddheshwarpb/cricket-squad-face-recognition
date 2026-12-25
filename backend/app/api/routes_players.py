"""Player roster, full dossier, portrait media, and unseen test quick-pick endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from app.core.config import DATA_DIR, ROOT_DIR
from app.db.models import Player, get_db
from app.schemas.api import (
    FormatStatOut,
    PlayerDossierResponse,
    PlayerListItem,
    PlayerListResponse,
    PlayerMomentOut,
    PlayerRecordOut,
)

router = APIRouter(prefix="/api", tags=["Players"])


@router.get("/players", response_model=PlayerListResponse)
def list_players(
    search: Optional[str] = Query(default=None, max_length=100),
    role: Optional[str] = Query(default=None, max_length=40),
    era: Optional[str] = Query(default=None, max_length=40),
    team: Optional[str] = Query(default=None, max_length=40),
    sort: str = Query(default="name_asc", pattern="^(name_asc|name_desc|refs_desc)$"),
    enrolled_only: bool = Query(default=True),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=60, ge=1, le=200),
    db: Session = Depends(get_db),
):
    q = db.query(Player)
    if enrolled_only:
        q = q.filter(Player.is_enrolled.is_(True))
    if search and search.strip():
        like = f"%{search.strip()}%"
        q = q.filter(Player.name.ilike(like) | Player.full_name.ilike(like) | Player.country.ilike(like))
    if role and role.strip() and role.lower() != "all":
        q = q.filter(Player.role.ilike(role.strip()))
    if era and era.strip() and era.lower() != "all":
        q = q.filter(Player.era.ilike(era.strip()))
    if team and team.strip() and team.lower() != "all":
        if team.lower() == "india":
            q = q.filter(Player.country == "India")
        elif team.lower() == "international":
            q = q.filter(Player.country != "India")
        else:
            q = q.filter(Player.country.ilike(team.strip()))

    if sort == "name_desc":
        q = q.order_by(desc(Player.name))
    elif sort == "refs_desc":
        q = q.order_by(desc(Player.reference_image_count), asc(Player.name))
    else:
        q = q.order_by(asc(Player.name))

    total = q.count()
    rows = q.offset((page - 1) * page_size).limit(page_size).all()

    items = [
        PlayerListItem(
            slug=p.slug,
            name=p.name,
            role=p.role,
            era=p.era,
            country=p.country,
            batting_style=p.batting_style,
            bowling_style=p.bowling_style,
            jersey_number=p.jersey_number,
            reference_image_count=p.reference_image_count,
            is_core_15=p.is_core_15,
            portrait_url=f"/api/media/portrait/{p.slug}",
            as_of=p.as_of,
        )
        for p in rows
    ]
    return PlayerListResponse(
        total=total,
        as_of_note="Roster era & career metadata verified as of 2026-03-01 (seed fallback 2021-08-16 where noted).",
        players=items,
    )


@router.get("/players/{slug}", response_model=PlayerDossierResponse)
def get_player_dossier(slug: str, db: Session = Depends(get_db)):
    player = db.query(Player).filter(Player.slug == slug).first()
    if not player:
        raise HTTPException(status_code=404, detail=f"Player '{slug}' not found.")

    fmt_order = {"Test": 0, "ODI": 1, "T20I": 2}
    stats = sorted(player.format_stats, key=lambda s: fmt_order.get(s.format_name, 99))

    return PlayerDossierResponse(
        slug=player.slug,
        name=player.name,
        full_name=player.full_name or player.name,
        role=player.role,
        era=player.era,
        country=player.country,
        batting_style=player.batting_style,
        bowling_style=player.bowling_style,
        born=player.born,
        jersey_number=player.jersey_number,
        bio=player.bio,
        reference_image_count=player.reference_image_count,
        is_core_15=player.is_core_15,
        portrait_url=f"/api/media/portrait/{player.slug}",
        as_of=player.as_of,
        source_url=player.source_url,
        format_stats=[
            FormatStatOut(
                format_name=s.format_name,
                matches=s.matches,
                innings=s.innings,
                runs=s.runs,
                highest_score=s.highest_score,
                batting_avg=s.batting_avg,
                strike_rate=s.strike_rate,
                hundreds=s.hundreds,
                fifties=s.fifties,
                wickets=s.wickets,
                best_bowling=s.best_bowling,
                bowling_avg=s.bowling_avg,
                economy=s.economy,
                five_wickets=s.five_wickets,
                catches=s.catches,
                stumpings=s.stumpings,
                as_of=s.as_of,
                source_url=s.source_url,
            )
            for s in stats
        ],
        records=[
            PlayerRecordOut(
                title=r.title,
                format_name=r.format_name,
                year=r.year,
                detail=r.detail,
                as_of=r.as_of,
                source_url=r.source_url,
            )
            for r in player.records
        ],
        moments=[
            PlayerMomentOut(
                year=m.year,
                title=m.title,
                venue=m.venue,
                opponent=m.opponent,
                format_name=m.format_name,
                description=m.description,
                as_of=m.as_of,
                source_url=m.source_url,
            )
            for m in sorted(player.moments, key=lambda x: x.year)
        ],
    )


@router.get("/media/portrait/{slug}")
def get_player_portrait(slug: str, db: Session = Depends(get_db)):
    player = db.query(Player).filter(Player.slug == slug).first()
    if player and player.portrait_path:
        p = (ROOT_DIR / player.portrait_path).resolve()
        if p.exists() and p.is_file() and DATA_DIR.resolve() in p.parents:
            return FileResponse(p)

    # Fallback: search data/samples or data/processed/<slug>
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        cand = DATA_DIR / "samples" / f"{slug}{ext}"
        if cand.exists():
            return FileResponse(cand)
    proc_dir = DATA_DIR / "processed" / slug
    if proc_dir.exists():
        imgs = sorted(proc_dir.glob("*.png"))
        if imgs:
            return FileResponse(imgs[0])

    raise HTTPException(status_code=404, detail="Portrait image not available.")


@router.get("/samples")
def list_sample_quick_picks(db: Session = Depends(get_db)):
    """Return real unseen test-split photos for Scanner quick-pick testing."""
    qp_path = DATA_DIR / "metadata" / "sample_quick_picks.json"
    if not qp_path.exists():
        return {"samples": []}
    raw_list = json.loads(qp_path.read_text(encoding="utf-8"))
    name_map = {p.slug: p.name for p in db.query(Player).all()}
    samples = []
    for item in raw_list:
        slug = item["slug"]
        fname = item["filename"]
        if (DATA_DIR / "samples" / fname).exists():
            samples.append(
                {
                    "slug": slug,
                    "name": item.get("label") or name_map.get(slug, " ".join(w.capitalize() for w in slug.split("_"))),
                    "filename": fname,
                    "image_url": f"/api/media/sample/{fname}",
                    "split": item.get("split", "test"),
                }
            )
    return {"samples": samples}


@router.get("/media/sample/{filename}")
def get_sample_image(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (DATA_DIR / "samples" / filename).resolve()
    samples_root = (DATA_DIR / "samples").resolve()
    if samples_root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(target)
