# PAVILION AI
Indian Cricket Team Member Face Identification & Analytics Studio
AI-Powered Computer Vision & Deep Learning Platform
Tagline: See the face. Know the player.

## YOUR ROLE
Operate as a multidisciplinary senior team:
- Senior Computer Vision Engineer
- Machine Learning and Deep Learning Engineer
- Python Backend Engineer
- Senior Full-Stack React Engineer
- UI/UX and Motion Designer
- Data Scientist
- QA and Testing Engineer

You are working inside Google Antigravity as an autonomous development agent. Research, architect, implement, test, debug, optimise and deliver the complete application.
This is an academic AIML project. It must demonstrate genuine machine learning and the finish of a professional sports-broadcast product. It must not be a basic image-classification script or a generic AI dashboard.

Critical priorities, in order:
1. Correct face detection and identification.
2. Reliable dataset preparation and honest evaluation.
3. Distinctive, immersive cricket-broadcast design.
4. Complete frontend/backend integration.
5. Real functionality, reliability and maintainability.

Do not build a beautiful static interface and claim the AI system is complete.

---

## LOOP 0: UNDERSTAND THE PRODUCT

### Core objective
Identify Indian cricketers from an uploaded photo, a drag-and-dropped image, an image URL or a webcam snapshot. After identification, show a stadium-broadcast-style player dossier with career statistics (Test, ODI, T20I), records, personal-best moments and latest news.

The system must:
- Accept an image.
- Detect every face in it.
- Align and preprocess each face.
- Generate a 512-dimensional facial embedding.
- Compare it with registered player identities.
- Return the best match and Top 3 candidates.
- Reject faces that do not match well enough.
- Present results in an interactive interface.

The system recognises only players in its registered index. It must never force an unknown face into a player class.

### Recognition scenarios
| Scenario | Condition | Required behaviour |
|---|---|---|
| A. Known player | Match passes the validated threshold | Show the player and link to the dossier |
| B. Unknown | Match does not pass | Show "Unknown: Umpire's Call" |
| C. No face | No usable face found | Explain why and give photo guidance |
| D. Multiple faces | Team huddle or group photo | Box every face; clicking a box shows that player's result |
| E. Low quality | Tiny, blurred, dark, occluded or heavily rotated | Warn the user and withhold unreliable identities |

Helmets, caps, beards and lighting changes are expected. Test them and report where recognition fails.

---

## LOOP 1: DATASET DISCOVERY AND AUDIT
Do not build the index until the data has been examined.

### 1.1 Candidate datasets
The figures below come from the dataset pages or third-party repositories and must be re-verified after download.
- `omkarjc27/indian-cricketers-images` (https://www.kaggle.com/datasets/omkarjc27/indian-cricketers-images): About 600 images, 15 Indian players, 30–50 each. Core starting set. Caution: Listed as CC0, but the author says images were scraped from Google without credit.
- `omkarjc27/cricket-players-faces` (https://www.kaggle.com/datasets/omkarjc27/cricket-players-faces): About 1,000 images, about 70 international players, 10–20 each. Extra angles for Indian players; non-Indians serve as unknowns. Keep non-Indian players out of the gallery index.
- `aviratgupta/indian-cricketers-dataset` (https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset): About 324 folders, about 7,700 files. Large roster expansion. Uneven classes and some unreadable files have been reported.
- `ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics` (https://www.kaggle.com/datasets/ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics): Test and ODI player and captain tables, sourced from Wikipedia. Seed for historical stats. No T20I data, and several years out of date.

Also search Google Dataset Search (https://datasetsearch.research.google.com/) for: Indian cricketer face dataset, Indian cricket players dataset, Indian cricket team member images.
Use an alternative dataset only if it has usable image files, identifiable classes and acceptable terms. Record the licence and provenance of each source. A licence label does not prove the uploader owned the photographs; document this as a limitation.

### 1.2 Access
Inspect the workspace first for downloaded data, the Kaggle CLI, configured credentials and existing artifacts.
If credentials are missing, give exact Windows PowerShell instructions, for example:
```powershell
pip install kaggle
kaggle datasets download -d omkarjc27/indian-cricketers-images -p data/raw/omkar_india --unzip
kaggle datasets download -d omkarjc27/cricket-players-faces -p data/raw/omkar_faces --unzip
kaggle datasets download -d aviratgupta/indian-cricketers-dataset -p data/raw/avirat --unzip
```
Never request, print or hardcode credentials. Do not scrape Google Images, Instagram or unrelated sites. Never fabricate images or dataset statistics.

### 1.3 Audit
Report:
- Total images and identities, and images per identity
- Formats and dimensions
- Corrupted, duplicate and near-duplicate files
- Images with no face or several faces
- Images where the labelled player cannot be reliably picked out
- Quality, pose and lighting variation
- Name spelling variants across datasets (map them to one slug)
- Class imbalance, with a distribution chart

Target 25–50 usable, diverse images per player. Enrol a player only with at least 15 usable faces; list excluded players and why. This is a quality target, not permission to duplicate samples.
Maintain `data/metadata/dataset_manifest.csv` with: image path, player slug, source dataset, source URL, licence, dimensions, face status, quality status, duplicate group and split.

### 1.4 Organisation
`data/ raw/<source>/<player>/ processed/<player_slug>/ splits/{train,validation,test,unknown}/ metadata/{dataset_manifest.csv,class_names.json,dataset_report.json}`
Keep originals separate from face crops. Never commit datasets or model binaries to Git.

---

## LOOP 2: CLEANING AND PREPROCESSING

### 2.1 Validation
Accept JPG, JPEG, PNG and WEBP. Verify file signature (not just extension), decode integrity, file size and pixel dimensions. Apply EXIF orientation. Guard against decompression bombs.

### 2.2 Face detection
Evaluate SCRFD (included in InsightFace buffalo_l), MTCNN (facenet-pytorch), RetinaFace and OpenCV YuNet. Choose on accuracy, CPU speed, installation reliability and licence. Haar Cascade may appear only as an educational baseline.

### 2.3 Extraction and alignment
For each face: bounding box, detection score, five landmarks, aligned crop at the model's input size, and a mapping back to original coordinates. Log failures with a reason.
For group photos in training folders, never assume the largest face is the labelled player. Flag these for manual review.

### 2.4 Quality gate
Check blur, face size, brightness, pose angle and obstruction. Return readable warnings. Do not silently discard images.

### 2.5 Duplicates
Use file hashes, perceptual hashes and embedding similarity. The two omkarjc27 sets may overlap, so deduplicate across sources. Near-duplicates must never span two splits.

---

## LOOP 3: MACHINE LEARNING ENGINE

### 3.1 Model
- Primary: InsightFace `buffalo_l` (SCRFD detector, ArcFace embeddings) on the ONNX Runtime CPU provider.
- Alternative: `facenet-pytorch` (MTCNN and InceptionResnetV1).
- Low-resource fallback: a smaller ONNX model pack.
InsightFace code and its pretrained weights have different licences. The public weights are for non-commercial research only. Document this restriction.
Put every model behind a `model_adapter.py` interface. Embeddings from different models are not interchangeable: store the model name and version with each index and refuse to load a mismatch.

### 3.2 Embeddings
Aligned face, model preprocessing, inference, 512-d vector, L2 normalisation, player label. Precompute reference embeddings into `.npy` and a FAISS index; never recompute them per request.

### 3.3 Classifiers to compare
- A. Cosine / FAISS: Player prototypes or nearest references, using inner product on normalised vectors
- B. SVM: SVM trained on embeddings
- C. Logistic Regression (optional): Linear classifier on embeddings
Compare them with the same leakage-safe protocol and pick the winner on validation results, never on training accuracy. Cosine matching also makes enrolling a new player simple.
Optionally add a HOG + SVM baseline to show how learned features compare with handcrafted ones.

### 3.4 Augmentation and training
Do not train a CNN from scratch; 10–50 images per player will overfit. If augmenting, apply small rotations, brightness, contrast and crop changes to training data only, after splitting.

---

## LOOP 4: OPEN-SET RECOGNITION AND CONFIDENCE

### 4.1 Rejection
Use the top similarity, the second-best similarity and the margin between them. Below the criteria, return "Unknown: Umpire's Call".

### 4.2 Threshold tuning
The original concept suggested rejecting below 0.65 similarity. Treat that as an example only, not a setting. ArcFace cosine scores for two photos of the same person are often below 0.65, so this value could reject many correct matches.
Tune the threshold on a validation set of known players, unknown identities, hard images and lookalikes. Save it in `artifacts/threshold.json` and report its effect on false acceptance and false rejection.

### 4.3 Presentation
Keep these distinct: raw cosine similarity, classifier score, calibrated confidence and recognition status.
The live confidence meter may show a percentage only if the score has been calibrated on validation data. Otherwise label it "Similarity" and show the raw value against the threshold line. Never call cosine similarity a probability.
For unknown results, do not present any candidate as identified. Closest candidates may appear in a collapsed "Below threshold" panel.

---

## LOOP 5: EVALUATION

### 5.1 Splits
Train, validation, test and a separate unknown-identity set. Group by source photo, event and duplicate group. Use about 70/15/15 where size permits, otherwise grouped cross-validation. State where grouping information is missing.
Split unknown identities too: some for threshold tuning, different ones for the final test.

### 5.2 Metrics
Accuracy, precision, recall, F1, macro-F1, per-player results, Top-1, Top-3, confusion matrix, False Acceptance Rate, False Rejection Rate, unknown-detection performance and latency.

### 5.3 Reports
Classification report, class distribution, similarity distributions (same player versus different player), threshold curve, confusion matrix and model comparison. Matplotlib or Seaborn offline; Recharts in the app. With hundreds of classes, show the most-confused pairs and a filterable heatmap.

### 5.4 Honesty
"High accuracy" is a goal to measure, not a claim to print. Never hardcode or invent a score. Save model version, class map, preprocessing settings and threshold with the artifacts.

---

## LOOP 6: CRICKET BROADCAST DESIGN SYSTEM
This is a top-priority section. The interface should feel like a live night-match broadcast combined with a modern interactive app.

### 6.1 Theme: "Wankhede Night Match / Team India Blue"
| Token | Hex | Use |
|---|---|---|
| Stadium Navy | `#060E1F` | Main background |
| Floodlight Cyan | `#00D4FF` | Scanner, bounding boxes, focus states |
| Electric Blue | `#0B4EA2` | Panels, primary actions |
| Saffron | `#FF9933` | Highlights |
| Gold | `#FFD166` | Records, seam sparks |
| Turf Green | `#166534` | Success states |
| Leather Red | `#B91C1C` | Ball, rejection, alerts |
Define these as Tailwind theme tokens. Check text contrast; dark blue and red text on navy will fail.

### 6.2 Typography and composition
Condensed display face for scores and player names (for example Barlow Condensed), clean sans-serif for reading text (for example Inter), tabular numerals for statistics. Use a 12-column desktop grid, strong hierarchy, pitch and seam textures at low opacity, and angled broadcast "lower-third" panels.

### 6.3 Avoid
Generic SaaS dashboards, purple gradients, heavy glassmorphism, floating blobs, random cricket icons, and glow on every element. Reserve cyan glow for scanning and focus.

### 6.4 Cricket cursor (`CricketCursor.tsx`)
- Default: miniature leather ball, rotating with pointer velocity.
- Over buttons and cards: miniature wooden bat; on click it swings and leaves a short golden seam-spark trail.
- Loading: spinning 3D-style ball with flashing LED stump bails.
- Provide an on/off toggle and remember the choice.
- Disable on touch devices and when `prefers-reduced-motion` is set; keep the native text cursor in inputs.
- Animate with transforms and `requestAnimationFrame` or motion values, without React re-renders on each pointer move. The click point must match the visible tip.

### 6.5 Broadcast animations
- DRS scan (`ThirdUmpireScan.tsx`): "Third Umpire: Checking" overlay, cyan boxes locking onto real detected coordinates, sweeping scanline and stump-style progress bar. Call `/api/detect` first to place the boxes, then `/api/identify`. Show only stages that really happen, and never delay a finished result by more than a brief transition.
- Scoreboard ticker: slim infinite marquee with sourced trivia, records or headlines; pauses on hover.
- Magnetic and ripple buttons: floodlight hover glow, press depth, seam ripple on click.
- Graphic wipes: blurred rotating reveals and staggered entrances for player cards.
- Scroll effects: spring physics and restrained scroll-linked motion.
- Every animation needs a reduced-motion alternative.

### 6.6 Visual assets
Use player imagery from the datasets (with the licence limitation stated) or properly licensed sources. No AI-generated portraits of real players. No BCCI, ICC or team logos without authorisation. Use neutral silhouettes as placeholders.

---

## LOOP 7: FRONTEND
Stack: React, Vite, TypeScript, Tailwind CSS, Framer Motion, Lucide React, Recharts, React Router.
A persistent scorebug-style top navigation links four routes. Show a clear "academic demo" notice and a footer.

### 7.1 Third Umpire: `/` (Scanner)
- Drag-and-drop, browse and URL input
- Webcam snapshot: camera opens only on click, captures one still, then stops; no continuous recognition
- Sample player quick-picks (real test images, run through the real API)
- Preview, replace, remove and analyse actions
- DRS overlay, bounding boxes and face selection
- Result panel: player name, photo, status, similarity or calibrated confidence meter, Top 3, margin, quality warnings, processing time
- A distinct "Umpire's Call" state and a Retry button
- Two-column desktop layout with the photo kept prominent; stacked on mobile

### 7.2 Dugout: `/players` (Gallery)
- Search and alphabetical sort
- Role filter: Batter, Bowler, All-Rounder, Wicketkeeper
- Era filter: Legends, Current Squad (stored with an "as of" date, editable in data)
- Hover-tilt trading cards (`PlayerCard.tsx`) with photo, name, role and reference-image count
- Pagination or virtualisation for large rosters
- Missing metadata shows as "Not available", never guessed

### 7.3 Player Dossier: `/player/:id`
- The `:id` is the player slug.
- Hero banner
- Test, ODI and T20I tabs
- Recharts radar and bar comparisons (handle missing formats and compare like with like)
- "Signature Records & Personal Best Moments" timeline
- "Latest News" feed with headline, source, date and outbound link
- "Stats as of" date and source on every data block

### 7.4 Model Insights: `/insights`
- Detector, embedding model, classifier, vector size, threshold and model version
- Pipeline diagram
- Dataset breakdown: images per player, processing failures, duplicates, quality and split distributions
- Accuracy metrics, confusion matrix, open-set metrics and model comparison
- Protected enrolment form: add a new player or more face photos
- Plain-language methodology and limitations for the academic presentation

---

## LOOP 8: BACKEND, DATA AND API
Stack: Python 3.11+, FastAPI (async, CORS, Pydantic, Swagger), InsightFace or facenet-pytorch, ONNX Runtime, OpenCV, NumPy, FAISS, scikit-learn, Pillow, Pandas, SQLAlchemy with SQLite (PostgreSQL optional).

### 8.1 Folder structure
`backend/ app/ main.py api/ routes_predict.py routes_players.py routes_news.py routes_insights.py routes_admin.py core/{config.py,logging.py} ml/ model_adapter.py detector.py embedder.py classifier.py quality.py services/ image_validator.py recognition_service.py news_service.py schemas/ db/{models.py,seed_players.py} scripts/ prepare_dataset.py build_dataset.py create_splits.py train_classifier.py evaluate_model.py artifacts/ tests/ requirements.txt`
`frontend/ src/ components/ CricketCursor.tsx ThirdUmpireScan.tsx ScorebugNavbar.tsx PlayerCard.tsx StatsCharts.tsx Ticker.tsx pages/ ScannerPage.tsx DugoutPage.tsx PlayerDossierPage.tsx ModelInsightsPage.tsx api/ hooks/ App.tsx`
`data/`
`docs/`

`prepare_dataset.py` cleans, deduplicates, detects and aligns. `build_dataset.py` computes embeddings and writes the `.npy` and FAISS indexes.

### 8.2 Endpoints
- `POST /api/detect` — Face boxes and quality warnings
- `POST /api/identify` — Single and multi-face identification (file or URL)
- `GET /api/players` — Roster with search and filters
- `GET /api/players/{slug}` — Full dossier
- `GET /api/players/{slug}/news` — Latest news
- `GET /api/ticker` — Ticker items
- `GET /api/dataset/summary` — Dataset statistics
- `GET /api/model/info` — Model configuration
- `GET /api/evaluation/summary` — Evaluation results
- `POST /api/admin/enroll` — Enrol a player or add photos
- `GET /api/health` — Health check

### 8.3 `/api/identify` response
```json
{
  "image": { "width": 0, "height": 0 },
  "processing_ms": 0,
  "model_version": "string",
  "faces": [
    {
      "face_id": 0,
      "bbox": { "x": 0, "y": 0, "width": 0, "height": 0 },
      "status": "identified | unknown | low_quality",
      "player": { "slug": "string", "name": "string" },
      "similarity": 0.0,
      "confidence_pct": null,
      "margin": 0.0,
      "top_matches": [
        { "slug": "string", "name": "string", "similarity": 0.0 }
      ],
      "career_summary": null,
      "warnings": []
    }
  ]
}
```
`player` and `career_summary` are `null` for unknown faces. `confidence_pct` stays `null` unless calibrated.

### 8.4 Player data and news
- Tables: `players`, `format_stats`, `records`, `moments`, `news_cache`.
- Fields include `role`, `era`, `as_of` and `source_url`.
- Seed Test and ODI history from the statistics dataset, then verify and update figures from reliable sources. T20I data needs a separate source. Begin with the core 15 players.
- Never invent statistics, records or moments from model memory.
- News: a permitted RSS feed or News API with a key in `.env`, cached with a time limit, with a JSON fallback that is visibly dated. Store headline, source, date and link, not full articles.

### 8.5 Engineering rules
Load models once at startup. Run inference off the async event loop. Limit file size, pixel count, faces per image and request rate. Return meaningful status codes. Never log images or embeddings.

---

## LOOP 9: INTEGRATION
Test the full path: upload, validate, detect, align, embed, match, threshold, respond, render.
Verify that:
- Each box maps to the right result, including after image resizing
- Names, slugs and photos match
- Candidates are sorted correctly
- Unknown faces show no identity
- Class names, index and model version are synchronised
- The frontend contains no mocked or hardcoded predictions

---

## LOOP 10: PRIVACY, SECURITY AND RESPONSIBLE USE
- Local-first inference with no external face-recognition APIs
- Temporary upload handling; delete after processing
- Never store embeddings from ordinary identification requests
- Enrolment is an explicit admin action, limited to Indian cricketers, protected by a token in `.env`, with a delete option
- New enrolments must pass quality and duplicate checks, then require re-evaluating the threshold
- URL input: allow only public http/https addresses, block private and local networks (including after redirects), set size and time limits
- Webcam is user-initiated snapshot only
- No CCTV, surveillance, background tracking, person search or demographic inference

---

## LOOP 11: TESTING
- Dataset: missing or empty folders, corrupt and unsupported files, duplicates, no face, multiple faces, invalid labels, split leakage.
- Recognition: every core player on unseen photos; helmets, caps, beards, poses, lighting, blur, low resolution; unknown people; lookalikes; group photos.
- Backend: valid and invalid uploads, size limits, blocked URLs, missing artifacts, model failures, unauthorised enrolment, news feed offline.
- Frontend: all routes, drag-and-drop, webcam permission denied, face selection, unknown state, loading and error states, cursor toggle, reduced motion, mobile layouts, console errors.
- Visual QA: run the app, inspect every page in a browser, and fix alignment, overflow, contrast and animation stutter. Compiling is not approval.

---

## LOOP 12: PERFORMANCE AND POLISH
Target: under 500 ms inference for a single-face image on a 16 GB laptop with integrated graphics, after model warm-up. Group photos may take longer.
Benchmark detection, embedding and matching separately and report real figures with the hardware used. If the target is missed, try a smaller detection size or lighter model and report the accuracy trade-off.
Then refine hierarchy, progress states, error messages, keyboard access and animation smoothness, and rerun the end-to-end workflow.

---

## PART 13: DOCUMENTATION
Write the project's final `README.md` covering: introduction, problem statement, objectives, features, stack, dataset sources and provenance, architecture, methodology, detection, embeddings, classifiers, unknown handling, evaluation, screenshots, installation, execution, limitations and future work.
Also provide `requirements.txt`, `package.json`, `.env.example`, `.gitignore`, dataset and model setup steps, and optional GPU notes.
Use Windows PowerShell as the main environment, with tested commands, adjusted to the final code and verified.

---

## PART 14: FINAL ACCEPTANCE CHECKLIST
- Computer vision: Real detection, alignment and quality checks; 512-d embeddings; Multi-face with clickable boxes; Unknown rejection with a validated threshold
- Machine learning: Dataset audit and deduplication; Leakage-safe splits; At least two classifiers compared; Independent test and open-set evaluation; Saved, versioned artifacts
- Frontend: Four routes working; Broadcast theme, cursor, DRS scan, ticker and ripple buttons; Upload, URL, webcam snapshot and quick-picks; Dossier tabs, charts, timeline and news; Responsive and accessible
- Backend: All endpoints working, with Swagger docs; Validation, error handling and URL safety; Protected enrolment; Temporary file cleanup
- Quality: No hardcoded predictions; No fabricated metrics or statistics; No dead buttons or broken navigation; No critical console or backend errors; Latency measured and reported; Documentation complete; End-to-end demonstration successful
