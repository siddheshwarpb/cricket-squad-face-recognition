# PAVILION AI — Indian Cricket Team Member Face Identification & Analytics Studio

**Tagline:** *See the face. Know the player.*

PAVILION AI is an academic AIML computer-vision and full-stack sports-broadcast application that detects, aligns, quality-gates, and identifies Indian and international cricketers (87 enrolled players) from uploaded images, public URLs, or single-frame webcam snapshots — with strict open-set rejection (*"Unknown: Umpire's Call"*) and a stadium-broadcast player dossier covering Test, ODI, and T20I statistics, records, personal-best moments, and latest news.

> **Academic Demo & Licence Notice:**
> - **Local-first inference:** All face detection and embedding extraction runs locally via ONNX Runtime (`CPUExecutionProvider`). No external face-recognition APIs are called, and ordinary uploaded images are never persisted or logged.
> - **InsightFace `buffalo_l` weights:** InsightFace code is MIT-licensed, while the pretrained `buffalo_l` model weights are licensed strictly for **non-commercial research purposes**.
> - **Dataset provenance:** Public Kaggle cricket image datasets carry CC0 or Original Authors labels, but uploaders scraped web imagery without verifiable photographer attribution. Images are used strictly for academic evaluation.

---

## Quick Start: Clone & Run

```bash
# 1. Clone the repository & configure environment
git clone https://github.com/siddheshwarpb/cricket-squad-face-recognition.git
cd cricket-squad-face-recognition
cp .env.example .env

# 2. Set up Python 3.11 virtual environment & install backend dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# 3. Download datasets via Kaggle CLI (see Section 9 for Windows PowerShell & details)
pip install kaggle
kaggle datasets download -d omkarjc27/indian-cricketers-images -p data/raw/omkar_india --unzip
kaggle datasets download -d omkarjc27/cricket-players-faces -p data/raw/omkar_faces --unzip
kaggle datasets download -d aviratgupta/indian-cricketers-dataset -p data/raw/avirat --unzip
kaggle datasets download -d ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics -p data/raw/stats_seed --unzip

# 4. Build cleaned crops, FAISS index, threshold, evaluation & player DB
python backend/scripts/prepare_dataset.py --scope expanded
python backend/scripts/promote_foreign_players.py
python backend/scripts/create_splits.py
python backend/scripts/build_dataset.py
python backend/scripts/train_classifier.py
python backend/scripts/evaluate_model.py
PYTHONPATH=backend python -m app.db.seed_players

# 5. Launch both Backend (port 8000) & Frontend (port 5173) with one command
chmod +x run.sh
./run.sh
```

> Open **http://127.0.0.1:5173** for the app and **http://127.0.0.1:8000/docs** for Swagger API docs. See [Section 9](#installation--execution-clone--run) for Windows PowerShell commands and `./run.sh --test`.

---

## Table of Contents
1. [Problem Statement & Objectives](#problem-statement--objectives)
2. [Key Features](#key-features)
3. [Technology Stack](#technology-stack)
4. [Dataset Sources, Provenance & Audit](#dataset-sources-provenance--audit)
5. [System Architecture & ML Methodology](#system-architecture--ml-methodology)
6. [Open-Set Recognition & Unknown Handling](#open-set-recognition--unknown-handling)
7. [Evaluation Results & Latency Benchmarks](#evaluation-results--latency-benchmarks)
8. [Screenshots](#screenshots)
9. [Installation & Execution (Clone & Run)](#installation--execution-clone--run)
10. [Known Limitations & Failure Modes](#known-limitations--failure-modes)
11. [Future Work](#future-work)

---

## Problem Statement & Objectives

Standard closed-set image classifiers force every input face into a known player class, producing false identifications whenever an unknown person, spectator, or international opponent appears. PAVILION AI solves this as an **open-set metric-learning and face-verification problem**:
1. Detect every face in single-player portraits or multi-player group huddles.
2. Align each face to a canonical 112×112 template via 5 facial landmarks.
3. Gate degraded faces (extreme blur, low resolution, severe underexposure/overexposure, extreme head pose, or heavy occlusion) and withhold unreliable predictions.
4. Generate a 512-dimensional L2-normalized ArcFace embedding and search a precomputed FAISS inner-product index.
5. Reject faces below the validation-tuned cosine similarity and margin criteria as **`Unknown: Umpire's Call`**.
6. Present results in a Wankhede Night Match broadcast UI linked to verified player dossiers.

---

## Key Features

- **Third Umpire Scanner (`/`):** Drag-and-drop, file upload, SSRF-safe public URL input, user-initiated single-frame webcam snapshot, and unseen test-split quick-picks (including multi-face group huddles and unregistered international players).
- **Live DRS Bounding Boxes:** Two-stage inference (`/api/detect` followed by `/api/identify`) locking responsive cyan/red/amber reticles onto exact pixel coordinates; clicking any face in a group photo updates the verdict panel.
- **The Dugout (`/players`):** Searchable, sortable, paginated gallery of **87 enrolled cricketers** (**49 Indian + 38 International** stars across Legends & Current Squad) with Role, Team (`All | India | International`), and Era filters.
- **Player Dossier (`/player/:id`):** Format-specific Test, ODI, and T20I statistics tabs, Recharts bar & radar format comparisons, Signature Records, Personal Best Moments timeline, and RSS-backed Latest News with visibly dated offline fallback.
- **Model Insights & Protected Enrolment (`/insights`):** Pipeline diagram, honest held-out test metrics, similarity distributions, FAR/FRR trade-off curves, classifier comparison, filterable per-player metrics, and token-protected (`X-Admin-Token`) incremental player enrolment.

---

## Technology Stack

- **Computer Vision & ML:** Python 3.11, InsightFace `2.2` (`buffalo_l`: SCRFD_10G_KPS detector + ArcFace R100 512-d ONNX), ONNX Runtime `1.32.0` (`CPUExecutionProvider`), FAISS (`faiss-cpu`), OpenCV, scikit-learn, scikit-image (HOG baseline), Pillow, ImageHash.
- **Backend & Database:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x + SQLite (`pavilion.db`), `httpx`, `defusedxml`.
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, Recharts, React Router, Lucide React.

---

## Dataset Sources, Provenance & Audit

| Source | Reported Contents | Intended Use | Provenance / Licence Caution |
|---|---|---|---|
| [`omkarjc27/indian-cricketers-images`](https://www.kaggle.com/datasets/omkarjc27/indian-cricketers-images) | 576 files, 15 core Indian players | Core starting set | Listed CC0 / Original Authors; web-scraped without photographer credit |
| [`omkarjc27/cricket-players-faces`](https://www.kaggle.com/datasets/omkarjc27/cricket-players-faces) | 995 files, 67 international players | Extra angles for 12 Indian players; 55 non-Indian players used strictly as unknowns | Original Authors; non-Indian classes kept out of gallery index |
| [`aviratgupta/indian-cricketers-dataset`](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset) | 7,687 files, 324 folders | Roster expansion (Legends & Current Squad) | Unspecified Kaggle default; uneven folders, 21 unsupported extensions (`.gif`/`.bmp`/`.jfif`), 13 corrupt files |
| [`ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics`](https://www.kaggle.com/datasets/ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics) | Test & ODI tables (up to 2021) | Historical stats baseline | Wikipedia-derived; no T20I stats, Excel-mangled `BBM`/`100/50` strings sanitized during seeding |

### Expanded Indian & International Roster Audit (`prepare_dataset.py` + `promote_foreign_players.py`)
- **Enrolled Gallery (`87` players):** **49 Indian cricketers** (`>= 15` usable faces; 1,278 aligned faces) + **38 Foreign International cricketers** (`>= 8` usable faces from `omkar_faces`, 392 aligned faces across Australia, England, New Zealand, South Africa, Sri Lanka, Afghanistan, Bangladesh, West Indies, and Pakistan). **1 Indian player excluded** (`Harmanpreet Kaur` — 14 usable faces < 15 minimum).
- **Unknown Evaluation Pool (`32` identities, `397` faces):** Remaining 17 `< 8`-face foreign identities from `omkar_faces` plus 15 held-out non-enrolled folders from `avirat`, split strictly by identity into `validation_unknown` (184 faces) and `test_unknown` (213 faces).
- **Leakage-safe grouped splits (`create_splits.py`):** `train = 1,179` (augmented to `4,716` for supervised comparison), `validation = 255`, `test = 254`, `validation_unknown = 184`, `test_unknown = 213`. Near-duplicates share a `duplicate_group` and never cross split boundaries.

---

## System Architecture & ML Methodology

1. **Image Validation (`image_validator.py`):** Enforces JPG/JPEG/PNG/WEBP magic bytes (not file extensions), Pillow `MAX_IMAGE_PIXELS` decompression-bomb limit (25 MP), 10 MB upload cap, EXIF orientation transposition, and SSRF protection on URLs (blocking private/loopback/link-local IPs before connect and across redirects).
2. **Detection Comparison:** On a 40-image benchmark from `omkar_india`, **SCRFD (`buffalo_l`)** achieved **97.5% detection rate (39/40)** with 5-point landmarks for affine alignment, versus **77.5% (31/40)** for the OpenCV Haar Cascade baseline.
3. **Alignment & Quality Gate (`quality.py`):** Warps each face via 5-point similarity transform (`112×112` BGR) and checks minimum face size (`< 36 px`), Laplacian blur (`< 22.0`), luminance (`< 35` or `> 225`), detection confidence (`< 0.42`), and landmark-derived head roll/yaw proxies.
4. **Embeddings & Classifiers (`build_dataset.py`, `train_classifier.py`):** Extracts L2-normalized 512-d ArcFace embeddings, builds FAISS `IndexFlatIP` indexes, and compares 5 models on the leakage-safe validation split:

| Model / Approach | Features | Val Top-1 Acc | Val Macro-F1 | Incremental Enrol |
|---|---|---:|---:|---|
| **Cosine Similarity (FAISS Gallery Top-3)** | ArcFace 512-d L2 | **99.22%** | **99.29%** | Yes |
| Cosine Similarity (FAISS Prototypes) | ArcFace 512-d L2 | 99.22% | 99.29% | Yes |
| Logistic Regression | ArcFace 512-d L2 | 99.22% | 99.59% | Retrain needed |
| SVM (RBF Kernel) | ArcFace 512-d L2 | 98.82% | 99.30% | Retrain needed |
| HOG + Linear SVM (Handcrafted Baseline) | HOG 1764-d (64×64) | 28.63% | 19.01% | Retrain needed |

---

## Open-Set Recognition & Unknown Handling

- **Why not a hardcoded `0.65` threshold?** Cross-pose, beard, and lighting variations on real match photography yield genuine same-player ArcFace cosine similarities in the `0.40–0.78` range; a `0.65` cutoff rejects most valid matches.
- **Validation-tuned operating point (`artifacts/threshold.json`):** Sweeping `(min_similarity, min_margin)` on `validation` (255 known) + `validation_unknown` (184 unseen identities) selected **`min_similarity = 0.330, min_margin = 0.070`** (`val TAR = 99.22%`, `val FAR = 0.00%`, `val FRR = 0.78%`).
- **Score Separation:** The UI displays **Raw Cosine Similarity** against the `0.330` threshold line separately from **Platt-calibrated Confidence (%)** (fitted on validation known/unknown pairs, Brier score `0.0115` on test). For unknown results, no player identity is shown; nearest candidates appear only inside a collapsed *"Below Threshold (Diagnostic Nearest Candidates)"* panel.

---

## Evaluation Results & Latency Benchmarks

### Held-Out Test & Open-Set Results (`evaluate_model.py`, 87 Classes)
Evaluated on **254 unseen known test images** + **213 unseen unknown images**:
- **Closed-Set Top-1 Accuracy:** **99.61%** (`253 / 254`)
- **Closed-Set Top-3 Accuracy:** **99.61%**
- **Closed-Set Macro-F1:** **99.83%**
- **Most-Confused Pairs:** `Hardik Pandya -> Virat Kohli (1)`
- **Open-Set True Acceptance Rate (TAR):** **98.82%**
- **Open-Set False Rejection Rate (FRR):** **0.79%**
- **Open-Set False Acceptance Rate (FAR):** **0.47%** (`1 / 213` unknowns)
- **Unknown Rejection Rate (TNR):** **99.53%**
- **Open-Set Overall Accuracy:** **99.14%**
- **Unknown Detection AUROC:** **0.9989**

### Single-Face Latency Benchmark (`benchmark_latency.py`)
Measured on **Linux x86_64 (`13th Gen Intel Core i5-13500H`, 16 GiB RAM, integrated graphics)** using ONNX Runtime `CPUExecutionProvider` (`ort_threads=6`) after warm-up across 15 test images (87-class gallery):

| Detection Size (`det_size`) | Detection (ms) | Align + Embed (ms) | FAISS Match (ms) | Mean Total (ms) | Target `< 500 ms` |
|---|---:|---:|---:|---:|---|
| `640 × 640` (Default) | 145.61 | 238.01 | 3.97 | **387.59 ms** | **Pass** |
| `480 × 480` | 88.10 | 224.85 | 4.57 | **317.52 ms** | **Pass** |
| `320 × 320` | 37.31 | 203.86 | 2.75 | **243.93 ms** | **Pass** |

*(Group photos with multiple faces scale linearly with face count during embedding extraction.)*

See [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) for the complete detector, classifier, open-set, and degradation stress-test breakdown.

---

## Screenshots

| Third Umpire Scanner (Identified) | Multi-Face Group Huddle |
|---|---|
| ![Scanner Identified](docs/screenshots/scanner_identified.png) | ![Multi-Face Group](docs/screenshots/scanner_multiface.png) |

| Unknown: Umpire's Call | The Dugout (49 Players) |
|---|---|
| ![Scanner Unknown](docs/screenshots/scanner_unknown.png) | ![Dugout Gallery](docs/screenshots/dugout_gallery.png) |

| Player Dossier | Model Insights & Telemetry |
|---|---|
| ![Player Dossier](docs/screenshots/player_dossier.png) | ![Model Insights](docs/screenshots/model_insights.png) |

---

## Installation & Execution (Clone & Run)

### Prerequisites
- **Python 3.11** (recommended for prebuilt InsightFace/FAISS wheels; on Windows, install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) if `insightface` compiles Cython extensions from source)
- **Node.js 20+** and **npm**
- **Kaggle CLI** (for downloading the image and stats datasets, since datasets and model binaries are not committed to Git)

### 1. Clone the Repository & Configure Environment
**Linux / macOS:**
```bash
git clone https://github.com/siddheshwarpb/cricket-squad-face-recognition.git
cd cricket-squad-face-recognition
cp .env.example .env
# Edit .env to set a strong ADMIN_ENROL_TOKEN before using admin enrolment
```

**Windows PowerShell:**
```powershell
git clone https://github.com/siddheshwarpb/cricket-squad-face-recognition.git
cd cricket-squad-face-recognition
Copy-Item .env.example .env
# Edit .env to set a strong ADMIN_ENROL_TOKEN before running admin enrolment
```

### 2. Backend Virtual Environment & Dependencies
**Linux / macOS:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

**Windows PowerShell:**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 3. Download Datasets (Kaggle CLI)
*(Configure `~/.kaggle/kaggle.json` or `%USERPROFILE%\.kaggle\kaggle.json` first.)*

**Linux / macOS:**
```bash
pip install kaggle
kaggle datasets download -d omkarjc27/indian-cricketers-images -p data/raw/omkar_india --unzip
kaggle datasets download -d omkarjc27/cricket-players-faces -p data/raw/omkar_faces --unzip
kaggle datasets download -d aviratgupta/indian-cricketers-dataset -p data/raw/avirat --unzip
kaggle datasets download -d ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics -p data/raw/stats_seed --unzip
```

**Windows PowerShell:**
```powershell
pip install kaggle
kaggle datasets download -d omkarjc27/indian-cricketers-images -p data\raw\omkar_india --unzip
kaggle datasets download -d omkarjc27/cricket-players-faces -p data\raw\omkar_faces --unzip
kaggle datasets download -d aviratgupta/indian-cricketers-dataset -p data\raw\avirat --unzip
kaggle datasets download -d ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics -p data\raw\stats_seed --unzip
```

### 4. Run Dataset Audit, ML Training & Evaluation Pipeline
*(Downloads InsightFace `buffalo_l` ONNX weights automatically on first run, builds `.npy` & FAISS indexes, tunes open-set threshold, and seeds `pavilion.db`.)*

**Linux / macOS:**
```bash
# Use --scope core for fast 15-player setup, or --scope expanded + promote_foreign_players.py for all 87 players
python backend/scripts/prepare_dataset.py --scope expanded
python backend/scripts/promote_foreign_players.py
python backend/scripts/create_splits.py
python backend/scripts/build_dataset.py
python backend/scripts/train_classifier.py
python backend/scripts/evaluate_model.py
python backend/scripts/benchmark_latency.py

PYTHONPATH=backend python -m app.db.seed_players --help
PYTHONPATH=backend python -m app.db.seed_players
```

**Windows PowerShell:**
```powershell
python backend\scripts\prepare_dataset.py --scope expanded
python backend\scripts\promote_foreign_players.py
python backend\scripts\create_splits.py
python backend\scripts\build_dataset.py
python backend\scripts\train_classifier.py
python backend\scripts\evaluate_model.py
python backend\scripts\benchmark_latency.py

# Seed SQLite player dossiers (set PYTHONPATH=backend from project root)
$env:PYTHONPATH = "backend"
python -m app.db.seed_players --help
python -m app.db.seed_players
```

### 5. Run Backend & Frontend

**Quick Start (Linux / macOS — single command via `run.sh`):**
```bash
chmod +x run.sh
./run.sh
```
Open `http://127.0.0.1:5173` in your browser (Swagger API docs at `http://127.0.0.1:8000/docs`).
Use `./run.sh --test` to run backend `pytest` checks plus frontend `tsc` and `vite build`, or `./run.sh --no-reload` to disable uvicorn auto-reload.

**Manual Two-Terminal Start (Windows PowerShell):**
**Terminal 1 (FastAPI + Swagger at `http://localhost:8000/docs`):**
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --app-dir backend --reload
```

**Terminal 2 (React + Vite at `http://localhost:5173`):**
```powershell
cd frontend
npm install
npm run dev
```

### 6. Run Automated Backend Tests
```powershell
.\.venv\Scripts\Activate.ps1
pytest backend\tests\test_api.py -v
```

*(Note on optional GPU acceleration: Replace `CPUExecutionProvider` in `backend/app/ml/model_adapter.py` with `["CUDAExecutionProvider", "CPUExecutionProvider"]` and install `onnxruntime-gpu` when running on an NVIDIA CUDA environment.)*

---

## Known Limitations & Failure Modes

- **Helmets & Sunglasses:** Full-face batting helmets with visors/grilles or dark wraparound sunglasses reduce SCRFD detection confidence and trigger `low_quality` / occlusion warnings (`stress_test_scenarios.py` confirmed cap/sunglasses triggers quality advisories).
- **Degraded Imaging:** Synthetic stress tests on held-out test photos confirmed that heavy Gaussian blur, severe underexposure (`14%` brightness), tiny resolutions (`48 px` width), and `45°` head tilt are correctly caught by the quality gate (`status = "low_quality"`) rather than producing spurious guesses.
- **Metadata Coverage:** The 15 core players and 13 curated expansion stars carry verified Test, ODI, and T20I stats/records/moments; remaining expansion players seed historical Test/ODI figures from `stats_seed` (as of `2021-08-16`) with unavailable fields explicitly shown as `"Not available"`.
- **Re-evaluating After Enrolment:** Adding new identities via `POST /api/admin/enroll` updates `.npy` and FAISS indexes immediately, and flags `re_evaluation_recommended: true` so `evaluate_model.py` / threshold tuning can be re-run.

---

## Future Work
- Automated periodic ESPNcricinfo/Cricbuzz verified stats synchronization for expansion players.
- Helmet-aware facial landmark detector fine-tuning and multi-frame broadcast video clip deduplication.
- Optional PostgreSQL + pgvector backend profile for multi-worker deployments.
