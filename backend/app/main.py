"""FastAPI application entrypoint for PAVILION AI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_admin import router as admin_router
from app.api.routes_insights import router as insights_router
from app.api.routes_news import router as news_router
from app.api.routes_players import router as players_router
from app.api.routes_predict import router as predict_router
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Player, get_session_factory, init_db
from app.schemas.api import HealthResponse
from app.services.recognition_service import recognition_service

logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    slug_to_name = {}
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        slug_to_name = {p.slug: p.name for p in db.query(Player).all()}
    finally:
        db.close()

    recognition_service.startup_load(slug_to_name=slug_to_name)
    logger.info("PAVILION AI startup complete.")
    yield


settings = get_settings()
app = FastAPI(
    title="PAVILION AI — Cricket Face Identification & Analytics Studio",
    description="Academic computer vision & deep learning API using InsightFace (SCRFD + ArcFace) and FAISS.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(predict_router)
app.include_router(players_router)
app.include_router(news_router)
app.include_router(insights_router)
app.include_router(admin_router)


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        db_players = db.query(Player).count()
    finally:
        db.close()

    clf = recognition_service.classifier
    return HealthResponse(
        status="ok" if (recognition_service.model_loaded and recognition_service.classifier_loaded) else "degraded",
        model_loaded=recognition_service.model_loaded,
        classifier_loaded=recognition_service.classifier_loaded,
        model_version=recognition_service.adapter.model_version if recognition_service.adapter else "unloaded",
        enrolled_players=len(clf.class_slugs) if clf and clf.loaded else 0,
        gallery_vectors=int(clf.gallery_index.ntotal) if clf and clf.gallery_index else 0,
        db_players=db_players,
        detail={"load_error": recognition_service.load_error} if recognition_service.load_error else None,
    )
