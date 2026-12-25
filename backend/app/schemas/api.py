"""Pydantic schemas for PAVILION AI REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ImageDimensions(BaseModel):
    width: int
    height: int


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class DetectFaceItem(BaseModel):
    face_id: int
    bbox: BoundingBox
    det_score: float
    is_low_quality: bool
    warnings: List[str] = Field(default_factory=list)
    quality_metrics: Dict[str, float] = Field(default_factory=dict)


class DetectResponse(BaseModel):
    image: ImageDimensions
    processing_ms: float
    detector: str
    faces: List[DetectFaceItem]


class PlayerRef(BaseModel):
    slug: str
    name: str


class TopMatchItem(BaseModel):
    slug: str
    name: str
    similarity: float


class CareerSummary(BaseModel):
    role: str
    era: str
    country: str = "India"
    jersey_number: str
    test_matches: Optional[int] = None
    odi_matches: Optional[int] = None
    t20i_matches: Optional[int] = None
    total_runs: int = 0
    total_wickets: int = 0
    portrait_url: Optional[str] = None
    as_of: str


class IdentifyFaceItem(BaseModel):
    face_id: int
    bbox: BoundingBox
    status: str  # "identified" | "unknown" | "low_quality"
    player: Optional[PlayerRef] = None
    similarity: float = 0.0
    confidence_pct: Optional[float] = None
    margin: float = 0.0
    top_matches: List[TopMatchItem] = Field(default_factory=list)
    career_summary: Optional[CareerSummary] = None
    warnings: List[str] = Field(default_factory=list)


class IdentifyResponse(BaseModel):
    image: ImageDimensions
    processing_ms: float
    model_version: str
    threshold: float
    faces: List[IdentifyFaceItem]


class IdentifyUrlRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)


class FormatStatOut(BaseModel):
    format_name: str
    matches: Optional[int] = None
    innings: Optional[int] = None
    runs: Optional[int] = None
    highest_score: Optional[str] = None
    batting_avg: Optional[float] = None
    strike_rate: Optional[float] = None
    hundreds: Optional[int] = None
    fifties: Optional[int] = None
    wickets: Optional[int] = None
    best_bowling: Optional[str] = None
    bowling_avg: Optional[float] = None
    economy: Optional[float] = None
    five_wickets: Optional[int] = None
    catches: Optional[int] = None
    stumpings: Optional[int] = None
    as_of: str
    source_url: str


class PlayerRecordOut(BaseModel):
    title: str
    format_name: str
    year: str
    detail: str
    as_of: str
    source_url: str


class PlayerMomentOut(BaseModel):
    year: str
    title: str
    venue: str
    opponent: str
    format_name: str
    description: str
    as_of: str
    source_url: str


class PlayerListItem(BaseModel):
    slug: str
    name: str
    role: str
    era: str
    country: str = "India"
    batting_style: str
    bowling_style: str
    jersey_number: str
    reference_image_count: int
    is_core_15: bool
    portrait_url: Optional[str] = None
    as_of: str


class PlayerListResponse(BaseModel):
    total: int
    as_of_note: str
    players: List[PlayerListItem]


class PlayerDossierResponse(BaseModel):
    slug: str
    name: str
    full_name: str
    role: str
    era: str
    country: str = "India"
    batting_style: str
    bowling_style: str
    born: str
    jersey_number: str
    bio: str
    reference_image_count: int
    is_core_15: bool
    portrait_url: Optional[str] = None
    as_of: str
    source_url: str
    format_stats: List[FormatStatOut]
    records: List[PlayerRecordOut]
    moments: List[PlayerMomentOut]


class NewsItemOut(BaseModel):
    headline: str
    source: str
    published_at: str
    url: str
    is_fallback: bool = False


class PlayerNewsResponse(BaseModel):
    slug: str
    player_name: str
    cache_status: str
    as_of_note: str
    items: List[NewsItemOut]


class TickerItem(BaseModel):
    id: str
    category: str
    text: str
    source: str


class TickerResponse(BaseModel):
    items: List[TickerItem]


class EnrolResponse(BaseModel):
    status: str
    slug: str
    name: str
    images_accepted: int
    images_rejected: int
    warnings: List[str]
    total_gallery_vectors: int
    re_evaluation_recommended: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    classifier_loaded: bool
    model_version: str
    enrolled_players: int
    gallery_vectors: int
    db_players: int
    detail: Optional[Dict[str, Any]] = None
