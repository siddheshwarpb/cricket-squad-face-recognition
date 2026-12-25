"""SQLAlchemy ORM models for players, format_stats, records, moments, and news_cache (Loop 8.4)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from app.core.config import get_settings

Base = declarative_base()


class Player(Base):
    __tablename__ = "players"

    id = Column(Integer, primary_key=True, autoincrement=True)
    slug = Column(String(128), unique=True, nullable=False, index=True)
    name = Column(String(160), nullable=False, index=True)
    full_name = Column(String(200), nullable=True)
    role = Column(String(64), nullable=False, default="Not available")  # Batter | Bowler | All-Rounder | Wicketkeeper
    era = Column(String(64), nullable=False, default="Current Squad")   # Legends | Current Squad
    country = Column(String(64), nullable=False, default="India", index=True)
    batting_style = Column(String(96), nullable=False, default="Not available")
    bowling_style = Column(String(96), nullable=False, default="Not available")
    born = Column(String(128), nullable=False, default="Not available")
    jersey_number = Column(String(16), nullable=False, default="Not available")
    bio = Column(Text, nullable=False, default="")
    reference_image_count = Column(Integer, nullable=False, default=0)
    is_core_15 = Column(Boolean, nullable=False, default=False)
    is_enrolled = Column(Boolean, nullable=False, default=True)
    as_of = Column(String(32), nullable=False, default="2026-12-25")
    source_url = Column(String(512), nullable=False, default="")
    portrait_path = Column(String(512), nullable=True)

    format_stats = relationship("FormatStat", back_populates="player", cascade="all, delete-orphan")
    records = relationship("PlayerRecord", back_populates="player", cascade="all, delete-orphan")
    moments = relationship("PlayerMoment", back_populates="player", cascade="all, delete-orphan")
    news_items = relationship("NewsCache", back_populates="player", cascade="all, delete-orphan")


class FormatStat(Base):
    __tablename__ = "format_stats"
    __table_args__ = (UniqueConstraint("player_id", "format_name", name="uq_player_format"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id", ondelete="CASCADE"), nullable=False)
    format_name = Column(String(16), nullable=False)  # Test | ODI | T20I
    matches = Column(Integer, nullable=True)
    innings = Column(Integer, nullable=True)
    runs = Column(Integer, nullable=True)
    highest_score = Column(String(16), nullable=True)
    batting_avg = Column(Float, nullable=True)
    strike_rate = Column(Float, nullable=True)
    hundreds = Column(Integer, nullable=True)
    fifties = Column(Integer, nullable=True)
    wickets = Column(Integer, nullable=True)
    best_bowling = Column(String(24), nullable=True)
    bowling_avg = Column(Float, nullable=True)
    economy = Column(Float, nullable=True)
    five_wickets = Column(Integer, nullable=True)
    catches = Column(Integer, nullable=True)
    stumpings = Column(Integer, nullable=True)
    as_of = Column(String(32), nullable=False, default="2026-12-25")
    source_url = Column(String(512), nullable=False, default="")

    player = relationship("Player", back_populates="format_stats")


class PlayerRecord(Base):
    __tablename__ = "records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(256), nullable=False)
    format_name = Column(String(32), nullable=False, default="All")
    year = Column(String(32), nullable=False, default="Not available")
    detail = Column(Text, nullable=False)
    as_of = Column(String(32), nullable=False, default="2026-12-25")
    source_url = Column(String(512), nullable=False, default="")

    player = relationship("Player", back_populates="records")


class PlayerMoment(Base):
    __tablename__ = "moments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id", ondelete="CASCADE"), nullable=False)
    year = Column(String(32), nullable=False)
    title = Column(String(256), nullable=False)
    venue = Column(String(160), nullable=False, default="Not available")
    opponent = Column(String(96), nullable=False, default="Not available")
    format_name = Column(String(32), nullable=False, default="ODI")
    description = Column(Text, nullable=False)
    as_of = Column(String(32), nullable=False, default="2026-12-25")
    source_url = Column(String(512), nullable=False, default="")

    player = relationship("Player", back_populates="moments")


class NewsCache(Base):
    __tablename__ = "news_cache"

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id", ondelete="CASCADE"), nullable=False)
    headline = Column(String(512), nullable=False)
    source = Column(String(128), nullable=False)
    published_at = Column(String(64), nullable=False)
    url = Column(String(1024), nullable=False)
    is_fallback = Column(Boolean, nullable=False, default=False)
    fetched_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    player = relationship("Player", back_populates="news_items")


_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
        _engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
    return _engine


def get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False, future=True)
    return _SessionLocal


def init_db() -> None:
    Base.metadata.create_all(bind=get_engine())


def get_db():
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
