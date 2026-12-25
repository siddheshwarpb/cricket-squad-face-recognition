import React, { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ChevronDown,
  ExternalLink,
  ImagePlus,
  Link2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
  Upload,
  UserX,
  X,
} from "lucide-react";
import {
  detectByFile,
  detectByUrl,
  fetchSamples,
  identifyByFile,
  identifyByUrl,
  mediaUrl,
} from "../api/client";
import { BroadcastButton } from "../components/BroadcastButton";
import { ThirdUmpireScan, type ScanPhase } from "../components/ThirdUmpireScan";
import type {
  DetectFaceItem,
  IdentifyFaceItem,
  IdentifyResponse,
  ImageDimensions,
  SampleQuickPick,
} from "../types/api";

interface ScannerPageProps {
  onLoadingChange: (loading: boolean) => void;
}

export const ScannerPage: React.FC<ScannerPageProps> = ({ onLoadingChange }) => {
  const [samples, setSamples] = useState<SampleQuickPick[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [activeUrlInput, setActiveUrlInput] = useState<string>("");
  const [submittedUrl, setSubmittedUrl] = useState<string>("");
  const [dragActive, setDragActive] = useState(false);

  // Camera state (user-initiated single snapshot only)
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState<string>("");
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Inference state
  const [phase, setPhase] = useState<ScanPhase>("idle");
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [imageDims, setImageDims] = useState<ImageDimensions | null>(null);
  const [detectedFaces, setDetectedFaces] = useState<DetectFaceItem[]>([]);
  const [identifyResult, setIdentifyResult] = useState<IdentifyResponse | null>(null);
  const [selectedFaceId, setSelectedFaceId] = useState<number>(0);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    let attempts = 0;

    const load = () => {
      fetchSamples()
        .then((data) => {
          if (!cancelled) setSamples(data);
        })
        .catch(() => {
          if (cancelled || attempts >= 15) return;
          attempts += 1;
          timer = window.setTimeout(load, 1500);
        });
    };

    load();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
      if (previewUrl.startsWith("blob:")) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [stopCamera, previewUrl]);

  const resetResults = () => {
    setPhase("idle");
    setErrorMsg("");
    setImageDims(null);
    setDetectedFaces([]);
    setIdentifyResult(null);
    setSelectedFaceId(0);
  };

  const setFilePreview = (file: File) => {
    if (previewUrl.startsWith("blob:")) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setSubmittedUrl("");
    setPreviewUrl(URL.createObjectURL(file));
    resetResults();
  };

  const handleClear = () => {
    if (previewUrl.startsWith("blob:")) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setSubmittedUrl("");
    setPreviewUrl("");
    resetResults();
  };

  const handleFilesSelected = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setFilePreview(files[0]);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    handleFilesSelected(e.dataTransfer.files);
  };

  const handleUseUrl = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = activeUrlInput.trim();
    if (!trimmed) return;
    if (previewUrl.startsWith("blob:")) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setSubmittedUrl(trimmed);
    setPreviewUrl(trimmed);
    resetResults();
  };

  const handleOpenCamera = async () => {
    setCameraError("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError("Webcam capture is not supported in this browser.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOpen(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      });
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Camera permission denied or unavailable: ${err.message}`
          : "Camera permission denied or unavailable."
      );
    }
  };

  const handleCaptureSnapshot = () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        stopCamera();
        if (blob) {
          const snap = new File([blob], `webcam-snapshot-${Date.now()}.jpg`, { type: "image/jpeg" });
          setFilePreview(snap);
        }
      },
      "image/jpeg",
      0.92
    );
  };

  const runAnalysis = async (fileOverride?: File, urlOverride?: string) => {
    const fileToRun = fileOverride ?? selectedFile;
    const urlToRun = urlOverride ?? submittedUrl;
    if (!fileToRun && !urlToRun) return;

    setErrorMsg("");
    setIdentifyResult(null);
    setDetectedFaces([]);
    setSelectedFaceId(0);
    setPhase("detecting");
    onLoadingChange(true);

    try {
      const detRes = fileToRun ? await detectByFile(fileToRun) : await detectByUrl(urlToRun);
      setImageDims(detRes.image);
      setDetectedFaces(detRes.faces);

      if (detRes.faces.length === 0) {
        setIdentifyResult({
          image: detRes.image,
          processing_ms: detRes.processing_ms,
          model_version: "SCRFD",
          threshold: 0,
          faces: [],
        });
        setPhase("done");
        onLoadingChange(false);
        return;
      }

      setPhase("identifying");
      const idRes = fileToRun ? await identifyByFile(fileToRun) : await identifyByUrl(urlToRun);
      setImageDims(idRes.image);
      setIdentifyResult(idRes);
      setSelectedFaceId(idRes.faces[0]?.face_id ?? 0);
      setPhase("done");
    } catch (err) {
      setPhase("error");
      setErrorMsg(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      onLoadingChange(false);
    }
  };

  const handleQuickPick = async (sample: SampleQuickPick) => {
    try {
      setErrorMsg("");
      const resp = await fetch(mediaUrl(sample.image_url));
      if (!resp.ok) throw new Error("Failed to load sample image.");
      const blob = await resp.blob();
      const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
      setFilePreview(file);
      await runAnalysis(file, "");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not load sample image.");
    }
  };

  const activeFace: IdentifyFaceItem | undefined =
    identifyResult?.faces.find((f) => f.face_id === selectedFaceId) ?? identifyResult?.faces[0];

  return (
    <div className="mx-auto max-w-7xl px-4 py-6">
      {/* Broadcast Section Header */}
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-blue-300/20 pb-4">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-floodlight-cyan">
            DRS Facial Recognition Console
          </p>
          <h1 className="font-display text-3xl sm:text-4xl font-extrabold uppercase tracking-wide text-white">
            Third Umpire Scanner
          </h1>
        </div>
        <p className="max-w-xl text-xs sm:text-sm text-slate-400">
          Upload a match photo, paste a public image URL, capture a single webcam snapshot, or pick an unseen
          test sample below.
        </p>
      </div>

      {/* Main 12-column desktop layout (7 left image + 5 right verdict) */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left column: Input + Prominent Photo + DRS Overlay */}
        <div className="space-y-4 lg:col-span-7">
          {!previewUrl && !cameraOpen && (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`flex min-h-[340px] flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-colors ${
                dragActive
                  ? "border-floodlight-cyan bg-electric-blue/20 shadow-scan"
                  : "border-blue-300/25 bg-stadium-panel/70 hover:border-floodlight-cyan/50"
              }`}
            >
              <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-full border border-floodlight-cyan/50 bg-electric-blue/30 text-floodlight-cyan">
                <Upload className="h-7 w-7" />
              </div>
              <h2 className="font-display text-2xl font-bold uppercase tracking-wide text-white">
                Drop Player or Squad Photo Here
              </h2>
              <p className="mt-1 text-sm text-slate-400">
                Supports JPG, JPEG, PNG, WEBP up to 10 MB • Multi-face group shots supported
              </p>

              <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
                <BroadcastButton onClick={() => fileInputRef.current?.click()}>
                  <ImagePlus className="h-4 w-4" />
                  Browse Image
                </BroadcastButton>
                <BroadcastButton variant="secondary" onClick={handleOpenCamera}>
                  <Camera className="h-4 w-4 text-saffron" />
                  Webcam Snapshot
                </BroadcastButton>
              </div>
            </div>
          )}

          {/* Hidden file input */}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => handleFilesSelected(e.target.files)}
          />

          {/* User-initiated single-frame webcam capture */}
          {cameraOpen && (
            <div className="rounded-xl border border-floodlight-cyan/60 bg-stadium-panel p-4">
              <div className="mb-3 flex items-center justify-between">
                <span className="font-display text-lg font-bold uppercase tracking-wider text-floodlight-cyan">
                  Webcam Single-Frame Snapshot
                </span>
                <button
                  type="button"
                  onClick={stopCamera}
                  className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
                  aria-label="Close webcam"
                >
                  <X className="h-5 w-5" />
                </button>
              </div>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="max-h-[400px] w-full rounded bg-black object-contain"
              />
              <div className="mt-3 flex items-center justify-between gap-3">
                <p className="text-xs text-slate-400">
                  Captures one still frame and stops the camera immediately.
                </p>
                <div className="flex gap-2">
                  <BroadcastButton variant="secondary" onClick={stopCamera}>
                    Cancel
                  </BroadcastButton>
                  <BroadcastButton onClick={handleCaptureSnapshot}>
                    <Camera className="h-4 w-4" />
                    Capture Still
                  </BroadcastButton>
                </div>
              </div>
            </div>
          )}

          {cameraError && (
            <div className="flex items-start gap-2 rounded-lg border border-leather-red/70 bg-leather-red/20 p-3 text-xs text-red-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-300" />
              <span>{cameraError}</span>
            </div>
          )}

          {/* Active Image Preview + DRS Scan Bounding Boxes */}
          {previewUrl && (
            <div className="space-y-3">
              <ThirdUmpireScan
                imageUrl={previewUrl}
                imageDims={imageDims}
                phase={phase}
                detectedFaces={detectedFaces}
                identifiedFaces={identifyResult?.faces ?? []}
                selectedFaceId={selectedFaceId}
                onSelectFace={setSelectedFaceId}
              />

              {/* Action Toolbar */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-blue-300/20 bg-stadium-panel p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <BroadcastButton
                    onClick={() => runAnalysis()}
                    disabled={phase === "detecting" || phase === "identifying"}
                  >
                    <Sparkles className="h-4 w-4" />
                    {phase === "detecting" || phase === "identifying"
                      ? "Analysing..."
                      : identifyResult
                      ? "Re-Analyse Photo"
                      : "Analyse with Third Umpire"}
                  </BroadcastButton>
                  <BroadcastButton
                    variant="secondary"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Replace
                  </BroadcastButton>
                  <BroadcastButton variant="ghost" onClick={handleOpenCamera}>
                    <Camera className="h-4 w-4" />
                    Webcam
                  </BroadcastButton>
                </div>
                <BroadcastButton variant="danger" onClick={handleClear}>
                  <Trash2 className="h-4 w-4" />
                  Remove
                </BroadcastButton>
              </div>
            </div>
          )}

          {/* Public Image URL Input */}
          <form
            onSubmit={handleUseUrl}
            className="flex flex-col gap-2 rounded-lg border border-blue-300/20 bg-stadium-panel p-3 sm:flex-row"
          >
            <div className="relative flex-1">
              <Link2 className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="url"
                value={activeUrlInput}
                onChange={(e) => setActiveUrlInput(e.target.value)}
                placeholder="Paste public http(s) image URL..."
                className="w-full rounded border border-blue-300/25 bg-stadium-navy py-2 pl-9 pr-3 text-sm text-white placeholder-slate-500 focus:border-floodlight-cyan focus:outline-none"
              />
            </div>
            <BroadcastButton type="submit" variant="secondary">
              Load URL
            </BroadcastButton>
          </form>

          {/* Real Unseen Test-Split Quick Picks */}
          {samples.length > 0 && (
            <div className="rounded-lg border border-blue-300/20 bg-stadium-panel p-3.5">
              <div className="mb-2.5 flex items-center justify-between">
                <h3 className="font-display text-sm font-bold uppercase tracking-wider text-gold">
                  Unseen Test Quick-Picks (Live API Inference)
                </h3>
                <span className="font-mono text-[10px] text-slate-400">Held-out test split</span>
              </div>
              <div className="flex flex-wrap gap-2">
                {samples.slice(0, 12).map((s) => (
                  <button
                    key={s.slug}
                    type="button"
                    onClick={() => handleQuickPick(s)}
                    className="flex items-center gap-2 rounded border border-blue-300/25 bg-stadium-elevated px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-floodlight-cyan hover:text-white"
                  >
                    <img
                      src={mediaUrl(s.image_url)}
                      alt={s.name}
                      className="h-6 w-6 rounded-full object-cover object-top"
                    />
                    <span>{s.name}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right column: Verdict Panel */}
        <div className="space-y-4 lg:col-span-5">
          {errorMsg && (
            <div className="rounded-lg border border-leather-red bg-leather-red/20 p-4 text-sm text-red-100">
              <div className="flex items-center gap-2 font-bold uppercase tracking-wide text-red-200">
                <AlertTriangle className="h-5 w-5" />
                <span>Request Rejected / Error</span>
              </div>
              <p className="mt-1.5 text-xs text-red-200">{errorMsg}</p>
              <BroadcastButton variant="secondary" onClick={() => runAnalysis()} className="mt-3">
                <RefreshCw className="h-3.5 w-3.5" />
                Retry
              </BroadcastButton>
            </div>
          )}

          {/* Idle State */}
          {!identifyResult && !errorMsg && (
            <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-6">
              <p className="font-mono text-xs uppercase tracking-widest text-floodlight-cyan">
                Ready for Review
              </p>
              <h2 className="mt-1 font-display text-2xl font-bold uppercase text-white">
                {previewUrl ? "Click 'Analyse with Third Umpire'" : "Awaiting Match Photo"}
              </h2>
              <p className="mt-2 text-sm text-slate-400">
                Every uploaded photo runs locally through SCRFD face detection, 5-landmark similarity alignment,
                quality gating, and 512-d ArcFace FAISS cosine matching with open-set threshold rejection.
              </p>
              <ul className="mt-4 space-y-2 border-t border-blue-300/20 pt-4 text-xs text-slate-300">
                <li>• Known Indian cricketers above threshold link directly to their full Career Dossier.</li>
                <li>• Unregistered individuals trigger <strong className="text-red-300">Unknown: Umpire&apos;s Call</strong>.</li>
                <li>• Group photos allow clicking any detected box to inspect each face independently.</li>
              </ul>
            </div>
          )}

          {/* Scenario C: No Face Detected */}
          {identifyResult && identifyResult.faces.length === 0 && (
            <div className="rounded-xl border border-saffron/60 bg-stadium-panel p-6">
              <div className="flex items-center gap-2.5 text-saffron">
                <UserX className="h-6 w-6" />
                <h2 className="font-display text-2xl font-bold uppercase tracking-wide">
                  No Usable Face Found
                </h2>
              </div>
              <p className="mt-2 text-sm text-slate-300">
                SCRFD did not detect a clear human face in this image ({identifyResult.processing_ms} ms).
              </p>
              <div className="mt-4 rounded-lg border border-blue-300/20 bg-stadium-navy p-3.5 text-xs text-slate-300">
                <p className="font-semibold text-white mb-1.5">Photo Guidance:</p>
                <ul className="space-y-1 text-slate-400">
                  <li>• Ensure the player&apos;s face is visible and not fully obscured by a helmet grille or back view.</li>
                  <li>• Use a well-lit photo where the face is at least 48×48 pixels.</li>
                  <li>• Avoid extreme distance crowd shots or heavy motion blur.</li>
                </ul>
              </div>
              <BroadcastButton variant="secondary" onClick={handleClear} className="mt-4">
                <RefreshCw className="h-4 w-4" />
                Try Another Photo
              </BroadcastButton>
            </div>
          )}

          {/* Multi-face selector strip (Scenario D) */}
          {identifyResult && identifyResult.faces.length > 1 && (
            <div className="rounded-lg border border-floodlight-cyan/40 bg-stadium-panel p-3">
              <p className="mb-2 font-mono text-[11px] uppercase tracking-wider text-floodlight-cyan">
                Multi-Face Huddle Detected ({identifyResult.faces.length} faces) — Click a box or pill:
              </p>
              <div className="flex flex-wrap gap-1.5">
                {identifyResult.faces.map((f) => {
                  const active = f.face_id === activeFace?.face_id;
                  const lbl =
                    f.status === "identified" && f.player
                      ? `#${f.face_id + 1} ${f.player.name}`
                      : f.status === "low_quality"
                      ? `#${f.face_id + 1} Low Quality`
                      : `#${f.face_id + 1} Unknown`;
                  return (
                    <button
                      key={f.face_id}
                      type="button"
                      onClick={() => setSelectedFaceId(f.face_id)}
                      className={`rounded border px-2.5 py-1 text-xs font-semibold transition-colors ${
                        active
                          ? "border-floodlight-cyan bg-electric-blue text-white"
                          : "border-blue-300/25 bg-stadium-navy text-slate-300 hover:border-slate-500"
                      }`}
                    >
                      {lbl}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Active Face Result Card */}
          {identifyResult && activeFace && (
            <div className="rounded-xl border border-blue-300/25/80 bg-stadium-panel shadow-broadcast overflow-hidden">
              {/* Scenario E: Low Quality */}
              {activeFace.status === "low_quality" && (
                <div className="p-6">
                  <div className="inline-flex items-center gap-2 rounded bg-saffron/20 px-3 py-1 text-xs font-bold uppercase tracking-wider text-saffron border border-saffron/50">
                    <AlertTriangle className="h-4 w-4" />
                    Low Quality — Identity Withheld
                  </div>
                  <h2 className="mt-3 font-display text-2xl font-bold uppercase text-white">
                    Unreliable Face Crop
                  </h2>
                  <p className="mt-1 text-sm text-slate-300">
                    To prevent false identification on degraded imagery, PAVILION AI withheld matching for Face #
                    {activeFace.face_id + 1}.
                  </p>
                  <ul className="mt-4 space-y-1.5 rounded-lg border border-saffron/30 bg-stadium-navy p-3 text-xs text-amber-200">
                    {activeFace.warnings.map((w, i) => (
                      <li key={i}>• {w}</li>
                    ))}
                  </ul>
                  <BroadcastButton variant="secondary" onClick={() => runAnalysis()} className="mt-4">
                    <RefreshCw className="h-4 w-4" />
                    Retry / Upload Clearer Photo
                  </BroadcastButton>
                </div>
              )}

              {/* Scenario B: Unknown ("Unknown: Umpire's Call") */}
              {activeFace.status === "unknown" && (
                <div className="p-6">
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-2 rounded bg-leather-red px-3 py-1 font-display text-sm font-bold uppercase tracking-widest text-white">
                      <ShieldAlert className="h-4 w-4" />
                      Unknown: Umpire&apos;s Call
                    </span>
                    <span className="font-mono text-xs text-slate-400 tabular-nums">
                      {identifyResult.processing_ms} ms
                    </span>
                  </div>

                  <h2 className="mt-3 font-display text-2xl font-bold uppercase text-white">
                    Not In Registered Player Index
                  </h2>
                  <p className="mt-1.5 text-sm text-slate-300">
                    This face did not clear the validated open-set similarity threshold (
                    <span className="font-mono text-gold">{identifyResult.threshold.toFixed(3)}</span>) and margin
                    criteria. No identity has been assigned.
                  </p>

                  {/* Similarity vs threshold bar (never called probability!) */}
                  <div className="mt-4 rounded-lg border border-blue-300/20 bg-stadium-navy p-3.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-slate-300">Top Raw Cosine Similarity</span>
                      <span className="font-mono tabular-nums text-red-300">
                        {activeFace.similarity.toFixed(4)} &lt; {identifyResult.threshold.toFixed(3)}
                      </span>
                    </div>
                    <div className="relative mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-leather-red"
                        style={{ width: `${Math.max(4, Math.min(100, activeFace.similarity * 100))}%` }}
                      />
                      <div
                        title={`Threshold: ${identifyResult.threshold}`}
                        className="absolute bottom-0 top-0 w-0.5 bg-gold"
                        style={{ left: `${Math.min(98, identifyResult.threshold * 100)}%` }}
                      />
                    </div>
                    <p className="mt-1.5 font-mono text-[11px] text-slate-400">
                      Margin vs 2nd candidate: {activeFace.margin.toFixed(4)}
                    </p>
                  </div>

                  {activeFace.warnings.length > 0 && (
                    <div className="mt-3 rounded border border-saffron/40 bg-saffron/10 p-2.5 text-xs text-amber-200">
                      {activeFace.warnings.map((w, i) => (
                        <div key={i}>• {w}</div>
                      ))}
                    </div>
                  )}

                  {/* Collapsed "Below threshold" diagnostic panel (Loop 4.3) */}
                  {activeFace.top_matches.length > 0 && (
                    <details className="mt-4 rounded-lg border border-blue-300/20 bg-stadium-navy/70 p-3">
                      <summary className="flex cursor-pointer items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200">
                        <span>Below Threshold (Diagnostic Nearest Candidates)</span>
                        <ChevronDown className="h-4 w-4" />
                      </summary>
                      <p className="mt-2 text-[11px] text-slate-400">
                        Shown strictly for academic inspection — these are NOT identifications.
                      </p>
                      <div className="mt-2 space-y-1.5">
                        {activeFace.top_matches.map((m, idx) => (
                          <div
                            key={m.slug}
                            className="flex items-center justify-between rounded bg-stadium-panel px-2.5 py-1.5 text-xs"
                          >
                            <span className="text-slate-300">
                              {idx + 1}. {m.name}
                            </span>
                            <span className="font-mono tabular-nums text-slate-400">
                              sim {m.similarity.toFixed(4)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}

                  <div className="mt-4 flex gap-2">
                    <BroadcastButton variant="secondary" onClick={() => runAnalysis()}>
                      <RefreshCw className="h-4 w-4" />
                      Retry
                    </BroadcastButton>
                  </div>
                </div>
              )}

              {/* Scenario A: Known Player Identified */}
              {activeFace.status === "identified" && activeFace.player && (
                <div>
                  <div className="flex items-center justify-between bg-turf-green/90 px-5 py-2.5 text-white">
                    <div className="flex items-center gap-2 font-display text-sm font-bold uppercase tracking-widest">
                      <CheckCircle2 className="h-4 w-4 text-emerald-200" />
                      <span>Player Identified</span>
                    </div>
                    <span className="font-mono text-xs text-emerald-100 tabular-nums">
                      {identifyResult.processing_ms} ms
                    </span>
                  </div>

                  <div className="p-5">
                    <div className="flex items-center gap-4">
                      {activeFace.career_summary?.portrait_url ? (
                        <img
                          src={mediaUrl(activeFace.career_summary.portrait_url)}
                          alt={activeFace.player.name}
                          className="h-20 w-20 rounded-lg border border-floodlight-cyan/60 object-cover object-top"
                        />
                      ) : null}
                      <div>
                        <p className="font-mono text-[11px] uppercase tracking-wider text-floodlight-cyan">
                          {activeFace.career_summary?.country || "Cricket"} •{" "}
                          {activeFace.career_summary?.role || "Cricketer"} •{" "}
                          {activeFace.career_summary?.era || "Indexed"}
                        </p>
                        <h2 className="font-display text-3xl font-extrabold uppercase tracking-wide text-white">
                          {activeFace.player.name}
                        </h2>
                        {activeFace.career_summary && (
                          <p className="mt-0.5 font-mono text-xs text-slate-300 tabular-nums">
                            {activeFace.career_summary.total_runs.toLocaleString()} Runs •{" "}
                            {activeFace.career_summary.total_wickets} Wickets
                          </p>
                        )}
                      </div>
                    </div>

                    {/* Raw Cosine Similarity vs Threshold + Calibrated Confidence (kept distinct!) */}
                    <div className="mt-5 space-y-3 rounded-lg border border-blue-300/20 bg-stadium-navy p-4">
                      <div>
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-slate-200">Raw Cosine Similarity</span>
                          <span className="font-mono tabular-nums text-floodlight-cyan">
                            {activeFace.similarity.toFixed(4)} (thresh {identifyResult.threshold.toFixed(3)})
                          </span>
                        </div>
                        <div className="relative mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-electric-blue to-floodlight-cyan"
                            style={{ width: `${Math.max(5, Math.min(100, activeFace.similarity * 100))}%` }}
                          />
                          <div
                            title={`Threshold: ${identifyResult.threshold}`}
                            className="absolute bottom-0 top-0 w-0.5 bg-gold"
                            style={{ left: `${Math.min(98, identifyResult.threshold * 100)}%` }}
                          />
                        </div>
                      </div>

                      <div className="flex items-center justify-between border-t border-blue-300/20 pt-2.5 text-xs">
                        <span className="text-slate-400">
                          Calibrated Confidence (Platt-scaled on val):
                        </span>
                        <span className="font-mono font-bold tabular-nums text-emerald-300">
                          {activeFace.confidence_pct !== null ? `${activeFace.confidence_pct.toFixed(1)}%` : "Not calibrated"}
                        </span>
                      </div>

                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-400">Margin over 2nd candidate:</span>
                        <span className="font-mono tabular-nums text-gold">+{activeFace.margin.toFixed(4)}</span>
                      </div>
                    </div>

                    {activeFace.warnings.length > 0 && (
                      <div className="mt-3 rounded border border-saffron/40 bg-saffron/10 p-2.5 text-xs text-amber-200">
                        <p className="font-semibold mb-1">Quality Advisory:</p>
                        {activeFace.warnings.map((w, i) => (
                          <div key={i}>• {w}</div>
                        ))}
                      </div>
                    )}

                    {/* Top 3 Candidates */}
                    <div className="mt-4">
                      <p className="mb-2 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                        Top 3 Gallery Candidates
                      </p>
                      <div className="space-y-1.5">
                        {activeFace.top_matches.map((m, idx) => (
                          <div
                            key={m.slug}
                            className={`flex items-center justify-between rounded border px-3 py-1.5 text-xs ${
                              idx === 0
                                ? "border-floodlight-cyan/50 bg-electric-blue/25 text-white"
                                : "border-blue-300/20 bg-stadium-navy text-slate-300"
                            }`}
                          >
                            <span className="font-medium">
                              #{idx + 1} {m.name}
                            </span>
                            <span className="font-mono tabular-nums text-floodlight-cyan">
                              {m.similarity.toFixed(4)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="mt-5 flex flex-wrap gap-2">
                      <Link
                        to={`/player/${activeFace.player.slug}`}
                        className="inline-flex flex-1 items-center justify-center gap-2 rounded-md bg-electric-blue px-4 py-2.5 text-sm font-bold uppercase tracking-wider text-white border border-floodlight-cyan/60 hover:bg-blue-700 hover:shadow-scan transition-all"
                      >
                        <span>Open Player Dossier</span>
                        <ExternalLink className="h-4 w-4" />
                      </Link>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
