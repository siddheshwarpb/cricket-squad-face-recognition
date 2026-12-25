# PAVILION AI — Evaluation & Stress-Test Report

All figures below come directly from `backend/artifacts/evaluation_summary.json`, `backend/artifacts/latency_benchmark.json`, `backend/artifacts/stress_test_report.json`, and `data/metadata/dataset_report.json`.

## 1. Roster & Split Summary (87 Enrolled Players)
- **Enrolled classes:** 87 (49 Indian + 38 International cricketers)
- **Excluded during audit:** `Harmanpreet Kaur` (14 usable faces after deduplication/quality gating, below the 15-face Indian enrolment minimum)
- **Unknown evaluation pool:** 32 completely unseen identities (397 usable faces), split by identity into `validation_unknown = 184` and `test_unknown = 213`
- **Leakage-safe grouped splits:** `train = 1,179` (`4,716` with training-only flips/brightness for supervised baselines), `validation = 255`, `test = 254`

## 2. Detector Comparison (40-Image `omkar_india` Sample)
| Detector | Images With Face | Detection Rate | Mean Latency |
|---|---:|---:|---:|
| **SCRFD (`buffalo_l`)** | 39 / 40 | **97.5%** | 86.08 ms |
| Haar Cascade Baseline | 31 / 40 | 77.5% | 58.62 ms |

## 3. Classifier Comparison (Validation Split, 255 Known Images)
| Approach | Features | Val Top-1 | Val Macro-F1 |
|---|---|---:|---:|
| **Cosine Similarity (FAISS Gallery Top-3)** | ArcFace 512-d L2 | **99.22%** | **99.29%** |
| Cosine Similarity (FAISS Prototypes) | ArcFace 512-d L2 | 99.22% | 99.29% |
| Logistic Regression | ArcFace 512-d L2 | 99.22% | 99.59% |
| SVM (RBF Kernel) | ArcFace 512-d L2 | 98.82% | 99.30% |
| HOG + Linear SVM (Handcrafted) | HOG 1764-d (64×64) | 28.63% | 19.01% |

## 4. Held-Out Test & Open-Set Results
- **Tuned threshold (`threshold.json`):** `min_similarity = 0.330`, `min_margin = 0.070`
- **Closed-set (`test = 254`):** Top-1 Accuracy **99.61%** (`253/254`), Top-3 **99.61%**, Macro-F1 **99.83%**
- **Open-set (`254` known + `213` unknown):** TAR **98.82%**, FRR **0.79%**, FAR **0.47%** (`1/213`), Unknown Rejection **99.53%**, AUROC **0.9989**, Platt Brier Score **0.0115**

## 5. Single-Face CPU Latency (`i5-13500H`, ONNX Runtime `ort_threads=6`)
| `det_size` | Detection | Align + Embed | FAISS Match | Mean Total | p95 Total |
|---:|---:|---:|---:|---:|---:|
| `640 × 640` | 145.61 ms | 238.01 ms | 3.97 ms | **387.59 ms** | 412.79 ms |
| `480 × 480` | 88.10 ms | 224.85 ms | 4.57 ms | **317.52 ms** | 352.02 ms |
| `320 × 320` | 37.31 ms | 203.86 ms | 2.75 ms | **243.93 ms** | 251.94 ms |

## 6. Degradation & Multi-Face Stress Tests (`stress_test_scenarios.py`)
- **Multi-face group huddles:** Flagged multi-face photos are excluded from single-identity training; during inference, each face is boxed, quality-checked, and scored independently (e.g., `Bhuvneshwar Kumar`, `Umesh Yadav`, and `Ravindra Jadeja` in `Image_25.jpg`).
- **Degraded inputs:** Synthetic heavy Gaussian blur (`25×25`), severe underexposure (`14%` brightness), tiny resolution (`48 px` width), and `45°` rotation trigger explicit quality warnings and return `status = "low_quality"` rather than guessing an identity.
