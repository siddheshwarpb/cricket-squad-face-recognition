import React from "react";
import { motion } from "framer-motion";
import type { DetectFaceItem, IdentifyFaceItem, ImageDimensions } from "../types/api";
import { useReducedMotionPref } from "../hooks/useReducedMotion";

export type ScanPhase = "idle" | "detecting" | "identifying" | "done" | "error";

interface ThirdUmpireScanProps {
  imageUrl: string;
  imageDims: ImageDimensions | null;
  phase: ScanPhase;
  detectedFaces: DetectFaceItem[];
  identifiedFaces: IdentifyFaceItem[];
  selectedFaceId: number;
  onSelectFace: (faceId: number) => void;
}

export const ThirdUmpireScan: React.FC<ThirdUmpireScanProps> = ({
  imageUrl,
  imageDims,
  phase,
  detectedFaces,
  identifiedFaces,
  selectedFaceId,
  onSelectFace,
}) => {
  const reducedMotion = useReducedMotionPref();
  const isScanning = phase === "detecting" || phase === "identifying";

  // Merge coordinates from identifiedFaces (once done) or detectedFaces (as soon as /api/detect returns)
  const boxes =
    identifiedFaces.length > 0
      ? identifiedFaces.map((f) => ({
          face_id: f.face_id,
          bbox: f.bbox,
          status: f.status,
          label:
            f.status === "identified" && f.player
              ? f.player.name
              : f.status === "low_quality"
              ? "LOW QUALITY"
              : "UMPIRE'S CALL",
        }))
      : detectedFaces.map((d) => ({
          face_id: d.face_id,
          bbox: d.bbox,
          status: d.is_low_quality ? ("low_quality" as const) : ("detecting" as const),
          label: d.is_low_quality ? "QUALITY CHECK" : `FACE #${d.face_id + 1}`,
        }));

  return (
    <div className="relative flex flex-col items-center justify-center rounded-lg border border-blue-300/20 bg-[#102247] p-3 overflow-hidden">
      {/* Broadcast Top Overlay Bar */}
      {isScanning && (
        <div className="mb-2 flex w-full items-center justify-between rounded border border-floodlight-cyan/50 bg-electric-blue/30 px-3 py-1.5">
          <div className="flex items-center gap-2">
            <span className="h-2.5 w-2.5 animate-ping rounded-full bg-floodlight-cyan" />
            <span className="font-display text-sm font-bold uppercase tracking-widest text-floodlight-cyan">
              Third Umpire: Checking
            </span>
          </div>
          <span className="font-mono text-xs text-slate-200">
            {phase === "detecting" ? "STAGE 1/2 — SCRFD FACE LOCK" : "STAGE 2/2 — ARCFACE 512-D MATCH"}
          </span>
        </div>
      )}

      {/* Tightly wrapped image container so percentage bboxes align identically at any viewport width */}
      <div className="relative inline-block max-w-full overflow-hidden rounded border border-slate-800">
        <img
          src={imageUrl}
          alt="Uploaded cricket subject for Third Umpire analysis"
          className="block max-h-[480px] w-auto max-w-full select-none object-contain"
        />

        {/* Sweeping DRS scanline during real backend processing */}
        {isScanning && !reducedMotion && (
          <motion.div
            aria-hidden="true"
            initial={{ top: "0%" }}
            animate={{ top: ["0%", "96%", "0%"] }}
            transition={{ duration: 1.6, repeat: Infinity, ease: "easeInOut" }}
            className="pointer-events-none absolute left-0 right-0 z-20 h-1 bg-gradient-to-r from-transparent via-floodlight-cyan to-transparent shadow-[0_0_18px_#00D4FF]"
          />
        )}

        {/* Real detected/identified face bounding boxes */}
        {imageDims &&
          imageDims.width > 0 &&
          imageDims.height > 0 &&
          boxes.map((box) => {
            const leftPct = (box.bbox.x / imageDims.width) * 100;
            const topPct = (box.bbox.y / imageDims.height) * 100;
            const widthPct = (box.bbox.width / imageDims.width) * 100;
            const heightPct = (box.bbox.height / imageDims.height) * 100;
            const isSelected = box.face_id === selectedFaceId;

            const borderColor =
              box.status === "identified"
                ? isSelected
                  ? "border-floodlight-cyan shadow-[0_0_18px_rgba(0,212,255,0.65)]"
                  : "border-emerald-400/80"
                : box.status === "unknown"
                ? isSelected
                  ? "border-leather-red shadow-[0_0_16px_rgba(185,28,28,0.75)]"
                  : "border-red-500/75"
                : box.status === "low_quality"
                ? "border-saffron"
                : "border-floodlight-cyan";

            const badgeBg =
              box.status === "identified"
                ? "bg-electric-blue text-white border-floodlight-cyan/70"
                : box.status === "unknown"
                ? "bg-leather-red text-white border-red-300/60"
                : box.status === "low_quality"
                ? "bg-amber-600 text-slate-950 border-amber-300"
                : "bg-stadium-navy/90 text-floodlight-cyan border-floodlight-cyan/60";

            return (
              <button
                key={box.face_id}
                type="button"
                onClick={() => onSelectFace(box.face_id)}
                style={{
                  left: `${leftPct}%`,
                  top: `${topPct}%`,
                  width: `${widthPct}%`,
                  height: `${heightPct}%`,
                }}
                aria-label={`Select face ${box.face_id + 1}: ${box.label}`}
                className={`absolute z-10 border-2 transition-all duration-150 focus:outline-none ${borderColor} ${
                  isSelected ? "bg-floodlight-cyan/10" : "hover:bg-white/5"
                }`}
              >
                {/* Broadcast corner reticles */}
                <span className="pointer-events-none absolute -left-0.5 -top-0.5 h-2.5 w-2.5 border-l-2 border-t-2 border-gold" />
                <span className="pointer-events-none absolute -right-0.5 -top-0.5 h-2.5 w-2.5 border-r-2 border-t-2 border-gold" />
                <span className="pointer-events-none absolute -bottom-0.5 -left-0.5 h-2.5 w-2.5 border-b-2 border-l-2 border-gold" />
                <span className="pointer-events-none absolute -bottom-0.5 -right-0.5 h-2.5 w-2.5 border-b-2 border-r-2 border-gold" />

                <span
                  className={`absolute left-1 whitespace-nowrap rounded border px-1.5 py-0.5 font-display text-[11px] font-bold uppercase tracking-wider ${
                    topPct < 8 ? "top-1" : "-top-6"
                  } ${badgeBg}`}
                >
                  {box.label}
                </span>
              </button>
            );
          })}
      </div>

      {/* Stump-style LED progress bar during scan */}
      {isScanning && (
        <div className="mt-3 flex w-full items-center gap-2">
          <div className="grid flex-1 grid-cols-3 gap-1.5">
            <div className="h-1.5 rounded-full bg-floodlight-cyan shadow-[0_0_8px_#00D4FF]" />
            <div
              className={`h-1.5 rounded-full transition-colors ${
                phase === "identifying"
                  ? "bg-floodlight-cyan shadow-[0_0_8px_#00D4FF]"
                  : "bg-slate-700"
              }`}
            />
            <div className="h-1.5 rounded-full bg-slate-700 animate-pulse" />
          </div>
          <span className="font-mono text-[10px] uppercase tracking-wider text-gold">DRS ACTIVE</span>
        </div>
      )}
    </div>
  );
};
