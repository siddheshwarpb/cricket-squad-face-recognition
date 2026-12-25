"""Seed SQLite database with verified player dossiers and stats_seed historical data (Loop 8.4)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, Optional

ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import DATA_DIR, ROOT_DIR
from app.core.logging import get_logger
from app.db.models import FormatStat, NewsCache, Player, PlayerMoment, PlayerRecord, get_session_factory, init_db
from app.db.players_data import VERIFIED_AS_OF, VERIFIED_PLAYER_DOSSIERS

logger = get_logger("seed_players")


def _safe_int(val: str | None) -> Optional[int]:
    if not val:
        return None
    cleaned = re.sub(r"\[.*?\]", "", str(val)).strip().replace(",", "")
    if cleaned in {"", "-", "0"}:
        return 0 if cleaned == "0" else None
    try:
        return int(float(cleaned))
    except ValueError:
        return None


def _safe_float(val: str | None) -> Optional[float]:
    if not val:
        return None
    cleaned = re.sub(r"\[.*?\]", "", str(val)).strip().replace(",", "")
    if cleaned in {"", "-"}:
        return None
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def _normalize_seed_name(name: str) -> str:
    s = re.sub(r"\d+$", "", re.sub(r"\[.*?\]", "", name).strip())
    s = s.lower().replace(".", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if s == "k l rahul":
        return "kl_rahul"
    if s == "m s dhoni":
        return "ms_dhoni"
    if s == "v v s laxman":
        return "vvs_laxman"
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _load_stats_seed_tables() -> Dict[str, Dict[str, dict]]:
    """Read historical Test and ODI tables from Kaggle stats_seed as fallback baseline for expansion players."""
    out: Dict[str, Dict[str, dict]] = {}
    stats_dir = DATA_DIR / "raw" / "stats_seed"
    odi_csv = stats_dir / "AllOdiPlayers.csv"
    test_csv = stats_dir / "AllTestplayers.csv"

    if odi_csv.exists():
        with odi_csv.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                slug = _normalize_seed_name(row.get("Name", ""))
                if not slug:
                    continue
                out.setdefault(slug, {})["ODI"] = {
                    "format_name": "ODI",
                    "matches": _safe_int(row.get("Mat")),
                    "innings": _safe_int(row.get("Inn")),
                    "runs": _safe_int(row.get("Runs")),
                    "highest_score": (row.get("HS") or "").strip() or None,
                    "batting_avg": _safe_float(row.get("Avg")),
                    "wickets": _safe_int(row.get("Wkt")),
                    "bowling_avg": _safe_float(row.get("Avg.1")),
                    "catches": _safe_int(row.get("Ca")),
                    "stumpings": _safe_int(row.get("St")),
                    "as_of": "2021-08-16",
                    "source_url": "https://www.kaggle.com/datasets/ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics",
                }

    if test_csv.exists():
        with test_csv.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                slug = _normalize_seed_name(row.get("Name", ""))
                if not slug:
                    continue
                out.setdefault(slug, {})["Test"] = {
                    "format_name": "Test",
                    "matches": _safe_int(row.get("Mat")),
                    "runs": _safe_int(row.get("Runs")),
                    "highest_score": (row.get("HS") or "").strip() or None,
                    "batting_avg": _safe_float(row.get("Avg")),
                    "wickets": _safe_int(row.get("Wkt")),
                    "bowling_avg": _safe_float(row.get("Ave")),
                    "catches": _safe_int(row.get("Ca")),
                    "stumpings": _safe_int(row.get("St")),
                    "as_of": "2021-08-16",
                    "source_url": "https://www.kaggle.com/datasets/ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics",
                }
    return out


def _find_portrait(slug: str) -> Optional[str]:
    samples_dir = DATA_DIR / "samples"
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        cand = samples_dir / f"{slug}{ext}"
        if cand.exists():
            return cand.relative_to(ROOT_DIR).as_posix()
    proc_dir = DATA_DIR / "processed" / slug
    if proc_dir.exists():
        files = sorted(proc_dir.glob("*.png"))
        if files:
            return files[0].relative_to(ROOT_DIR).as_posix()
    return None


def seed_database(reset: bool = True) -> int:
    init_db()
    SessionLocal = get_session_factory()
    session = SessionLocal()

    class_names_path = DATA_DIR / "metadata" / "class_names.json"
    enrolled_map: Dict[str, dict] = {}
    if class_names_path.exists():
        data = json.loads(class_names_path.read_text(encoding="utf-8"))
        enrolled_map = {c["slug"]: c for c in data.get("classes", [])}

    seed_tables = _load_stats_seed_tables()

    try:
        if reset:
            session.query(NewsCache).delete()
            session.query(PlayerMoment).delete()
            session.query(PlayerRecord).delete()
            session.query(FormatStat).delete()
            session.query(Player).delete()
            session.commit()

        # Union of enrolled players and verified dossiers
        target_slugs = sorted(set(enrolled_map.keys()) | set(VERIFIED_PLAYER_DOSSIERS.keys()))
        seeded_count = 0

        for slug in target_slugs:
            enr = enrolled_map.get(slug, {})
            dossier = VERIFIED_PLAYER_DOSSIERS.get(slug)
            portrait = _find_portrait(slug)
            ref_count = int(enr.get("usable_images", 0))
            is_core = bool(enr.get("is_core_15", slug in VERIFIED_PLAYER_DOSSIERS))
            is_enrolled = slug in enrolled_map

            if dossier:
                player = Player(
                    slug=slug,
                    name=dossier["name"],
                    full_name=dossier.get("full_name", dossier["name"]),
                    role=dossier["role"],
                    era=dossier["era"],
                    country=dossier.get("country", enr.get("country", "India")),
                    batting_style=dossier.get("batting_style", "Not available"),
                    bowling_style=dossier.get("bowling_style", "Not available"),
                    born=dossier.get("born", "Not available"),
                    jersey_number=dossier.get("jersey_number", "Not available"),
                    bio=dossier.get("bio", ""),
                    reference_image_count=ref_count,
                    is_core_15=is_core,
                    is_enrolled=is_enrolled,
                    as_of=dossier.get("as_of", VERIFIED_AS_OF),
                    source_url=dossier.get("source_url", ""),
                    portrait_path=portrait,
                )
                session.add(player)
                session.flush()

                for fmt in dossier.get("formats", []):
                    session.add(
                        FormatStat(
                            player_id=player.id,
                            as_of=dossier.get("as_of", VERIFIED_AS_OF),
                            source_url=dossier.get("source_url", ""),
                            **fmt,
                        )
                    )
                for rec in dossier.get("records", []):
                    session.add(
                        PlayerRecord(
                            player_id=player.id,
                            as_of=dossier.get("as_of", VERIFIED_AS_OF),
                            source_url=dossier.get("source_url", ""),
                            **rec,
                        )
                    )
                for mom in dossier.get("moments", []):
                    session.add(
                        PlayerMoment(
                            player_id=player.id,
                            as_of=dossier.get("as_of", VERIFIED_AS_OF),
                            source_url=dossier.get("source_url", ""),
                            **mom,
                        )
                    )
            else:
                # Expansion player without full curated dossier: seed from stats_seed CSV + verified role/era directory
                display_name = enr.get("name") or " ".join(p.capitalize() for p in slug.split("_"))
                hist = seed_tables.get(slug, {})
                test_row = hist.get("Test", {})
                odi_row = hist.get("ODI", {})

                known_role_era = {
                    "kapil_dev": ("All-Rounder", "Legends"),
                    "sunil_gavaskar": ("Batter", "Legends"),
                    "vvs_laxman": ("Batter", "Legends"),
                    "gautam_gambhir": ("Batter", "Legends"),
                    "suresh_raina": ("All-Rounder", "Legends"),
                    "ashish_nehra": ("Bowler", "Legends"),
                    "ishant_sharma": ("Bowler", "Legends"),
                    "ajinkya_rahane": ("Batter", "Legends"),
                    "cheteshwar_pujara": ("Batter", "Legends"),
                    "shubman_gill": ("Batter", "Current Squad"),
                    "mohammed_siraj": ("Bowler", "Current Squad"),
                    "ishan_kishan": ("Wicketkeeper", "Current Squad"),
                    "sanju_samson": ("Wicketkeeper", "Current Squad"),
                    "axar_patel": ("All-Rounder", "Current Squad"),
                    "shardul_thakur": ("All-Rounder", "Current Squad"),
                    "washington_sundar": ("All-Rounder", "Current Squad"),
                    "deepak_chahar": ("Bowler", "Current Squad"),
                    "prithvi_shaw": ("Batter", "Current Squad"),
                    "umesh_yadav": ("Bowler", "Legends"),
                    "irfan_pathan": ("All-Rounder", "Legends"),
                    "jhulan_goswami": ("Bowler", "Legends"),
                    "adam_zampa": ("Bowler", "Current Squad"),
                    "adil_rashid": ("Bowler", "Current Squad"),
                    "alex_carey": ("Wicketkeeper", "Current Squad"),
                    "angelo_mathews": ("All-Rounder", "Current Squad"),
                    "anrich_nortje": ("Bowler", "Current Squad"),
                    "gulbadin_naib": ("All-Rounder", "Current Squad"),
                    "imam_ul_haq": ("Batter", "Current Squad"),
                    "isuru_udana": ("Bowler", "Legends"),
                    "jason_behrendorff": ("Bowler", "Current Squad"),
                    "jason_holder": ("All-Rounder", "Current Squad"),
                    "jason_roy": ("Batter", "Current Squad"),
                    "jeevan_mendis": ("All-Rounder", "Legends"),
                    "jp_duminy": ("All-Rounder", "Legends"),
                    "kemar_roach": ("Bowler", "Current Squad"),
                    "kusal_perera": ("Wicketkeeper", "Current Squad"),
                    "marcus_stoinis": ("All-Rounder", "Current Squad"),
                    "mohammad_hafeez": ("All-Rounder", "Legends"),
                    "mujeeb_ur_rahman": ("Bowler", "Current Squad"),
                    "nathan_coulter_nile": ("Bowler", "Legends"),
                    "ross_taylor": ("Batter", "Legends"),
                    "shoaib_malik": ("All-Rounder", "Legends"),
                    "thisara_perera": ("All-Rounder", "Legends"),
                    "tom_curran": ("All-Rounder", "Current Squad"),
                }
                country = enr.get("country", "India")
                if slug in known_role_era:
                    inferred_role, inferred_era = known_role_era[slug]
                else:
                    total_w = (test_row.get("wickets") or 0) + (odi_row.get("wickets") or 0)
                    total_r = (test_row.get("runs") or 0) + (odi_row.get("runs") or 0)
                    total_st = (test_row.get("stumpings") or 0) + (odi_row.get("stumpings") or 0)
                    if total_st > 0:
                        inferred_role = "Wicketkeeper"
                    elif total_w >= 80 and total_r >= 1500:
                        inferred_role = "All-Rounder"
                    elif total_w >= 40 and total_r < 1200:
                        inferred_role = "Bowler"
                    elif total_r > 0 or total_w > 0:
                        inferred_role = "Batter"
                    else:
                        inferred_role = "Not available"
                    inferred_era = "Legends" if hist else "Not available"

                player = Player(
                    slug=slug,
                    name=display_name,
                    full_name=display_name,
                    role=inferred_role,
                    era=inferred_era,
                    country=country,
                    batting_style="Not available",
                    bowling_style="Not available",
                    born="Not available",
                    jersey_number="Not available",
                    bio=(
                        f"International cricketer representing {country} (seeded from Cricket Players Faces dataset; extended stats marked Not available)."
                        if country != "India"
                        else "Historical statistics seeded from Kaggle Test/ODI tables; extended format metadata marked as Not available."
                    ),
                    reference_image_count=ref_count,
                    is_core_15=False,
                    is_enrolled=is_enrolled,
                    as_of="2021-08-16" if hist else VERIFIED_AS_OF,
                    source_url=(
                        "https://www.kaggle.com/datasets/omkarjc27/cricket-players-faces"
                        if country != "India"
                        else "https://www.kaggle.com/datasets/ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics"
                    ),
                    portrait_path=portrait,
                )
                session.add(player)
                session.flush()

                for fmt_name in ("Test", "ODI"):
                    if fmt_name in hist:
                        session.add(FormatStat(player_id=player.id, **hist[fmt_name]))

            seeded_count += 1

        session.commit()
        logger.info("Seeded %d players into SQLite database.", seeded_count)
        return seeded_count
    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed PAVILION AI SQLite player database.")
    parser.add_argument("--no-reset", action="store_true", help="Do not clear existing rows before seeding.")
    args = parser.parse_args()
    seed_database(reset=not args.no_reset)


if __name__ == "__main__":
    main()
