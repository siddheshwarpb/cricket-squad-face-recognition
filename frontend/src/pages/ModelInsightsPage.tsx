import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertCircle, CheckCircle2, Cpu, Database, Lock, ShieldCheck, Upload } from "lucide-react";
import {
  enrollPlayerAdmin,
  fetchDatasetSummary,
  fetchEvaluationSummary,
  fetchModelInfo,
  mediaUrl,
} from "../api/client";
import { BroadcastButton } from "../components/BroadcastButton";

export const ModelInsightsPage: React.FC = () => {
  const [datasetSummary, setDatasetSummary] = useState<any>(null);
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [evalSummary, setEvalSummary] = useState<any>(null);
  const [error, setError] = useState("");
  const [cmSearch, setCmSearch] = useState("");

  // Protected Admin Enrolment Form state
  const [adminToken, setAdminToken] = useState("");
  const [enrolName, setEnrolName] = useState("");
  const [enrolRole, setEnrolRole] = useState("Batter");
  const [enrolEra, setEnrolEra] = useState("Current Squad");
  const [confirmIndian, setConfirmIndian] = useState(false);
  const [enrolFiles, setEnrolFiles] = useState<File[]>([]);
  const [enrolBusy, setEnrolBusy] = useState(false);
  const [enrolResult, setEnrolResult] = useState<any>(null);
  const [enrolError, setEnrolError] = useState("");

  const loadAll = () => {
    Promise.all([fetchDatasetSummary(), fetchModelInfo(), fetchEvaluationSummary()])
      .then(([ds, mi, ev]) => {
        setDatasetSummary(ds);
        setModelInfo(mi);
        setEvalSummary(ev);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load ML telemetry."));
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleEnrolSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setEnrolError("");
    setEnrolResult(null);
    if (!adminToken.trim()) {
      setEnrolError("Admin token is required (matches ADMIN_ENROL_TOKEN in .env).");
      return;
    }
    if (enrolFiles.length === 0) {
      setEnrolError("Select at least one clear single-face portrait image.");
      return;
    }
    setEnrolBusy(true);
    try {
      const res = await enrollPlayerAdmin({
        token: adminToken.trim(),
        name: enrolName.trim(),
        role: enrolRole,
        era: enrolEra,
        confirmIndian,
        files: enrolFiles,
      });
      setEnrolResult(res);
      setEnrolFiles([]);
      loadAll();
    } catch (err) {
      setEnrolError(err instanceof Error ? err.message : "Enrolment failed.");
    } finally {
      setEnrolBusy(false);
    }
  };

  const closed = evalSummary?.closed_set_metrics;
  const openSet = evalSummary?.open_set_metrics;
  const latency = evalSummary?.latency_benchmark;

  const perPlayerChart = (datasetSummary?.enrolled_players || []).map((p: any) => ({
    name: p.name,
    usable_images: p.usable_images,
  }));

  const filteredPlayers = (evalSummary?.per_player_metrics || []).filter((p: any) =>
    p.name.toLowerCase().includes(cmSearch.toLowerCase())
  );

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 space-y-8">
      <div className="border-b border-blue-300/20 pb-4">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-gold">
          Academic ML Audit &amp; Open-Set Telemetry
        </p>
        <h1 className="font-display text-3xl sm:text-4xl font-extrabold uppercase tracking-wide text-white">
          Model Insights &amp; Evaluation
        </h1>
      </div>

      {error && (
        <div className="rounded-lg border border-leather-red bg-leather-red/20 p-4 text-sm text-red-100">
          {error}
        </div>
      )}

      {/* Architecture Config Cards */}
      {modelInfo && (
        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-4">
            <p className="font-mono text-xs uppercase text-floodlight-cyan">Detector &amp; Alignment</p>
            <p className="mt-1 font-display text-2xl font-bold text-white">
              {modelInfo.model_meta.detector}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              5-landmark similarity transform to {modelInfo.model_meta.input_size.join("×")}px BGR
            </p>
          </div>
          <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-4">
            <p className="font-mono text-xs uppercase text-saffron">Embedding Backbone</p>
            <p className="mt-1 font-display text-2xl font-bold text-white">
              {modelInfo.model_meta.model_name} ({modelInfo.model_meta.embedding_dim}-d)
            </p>
            <p className="mt-1 font-mono text-[11px] text-slate-400">
              Version: {modelInfo.model_meta.model_version}
            </p>
          </div>
          <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-4">
            <p className="font-mono text-xs uppercase text-gold">Open-Set Classifier &amp; Threshold</p>
            <p className="mt-1 font-display text-2xl font-bold text-white">
              {modelInfo.threshold_config.scoring_mode} (FAISS)
            </p>
            <p className="mt-1 font-mono text-xs text-slate-300">
              min_sim={modelInfo.threshold_config.min_similarity} • min_margin=
              {modelInfo.threshold_config.min_margin}
            </p>
          </div>
        </section>
      )}

      {/* Inference Pipeline Flow Diagram */}
      <section className="rounded-xl border border-blue-300/20 bg-stadium-panel p-5">
        <h2 className="mb-4 flex items-center gap-2 font-display text-xl font-bold uppercase text-white">
          <Cpu className="h-5 w-5 text-floodlight-cyan" />
          End-to-End Computer Vision Pipeline
        </h2>
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-7">
          {[
            { step: "01", title: "Validate", desc: "Magic bytes, EXIF & bomb guard" },
            { step: "02", title: "Detect", desc: "SCRFD bounding boxes + 5 kps" },
            { step: "03", title: "Align", desc: "112×112 ArcFace warp" },
            { step: "04", title: "Quality Gate", desc: "Size, blur, lighting, pose" },
            { step: "05", title: "Embed", desc: "512-d L2-normalized vector" },
            { step: "06", title: "FAISS Match", desc: "Inner product vs gallery" },
            { step: "07", title: "Open-Set Gate", desc: "Threshold + margin reject" },
          ].map((s) => (
            <div key={s.step} className="rounded-lg border border-blue-300/20 bg-stadium-navy p-3">
              <span className="font-mono text-[10px] font-bold text-floodlight-cyan">STAGE {s.step}</span>
              <p className="mt-0.5 font-display text-lg font-bold uppercase text-white">{s.title}</p>
              <p className="mt-1 text-[11px] text-slate-400">{s.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Held-Out Test & Open-Set Evaluation Metrics */}
      {evalSummary && (
        <section className="space-y-4">
          <h2 className="font-display text-2xl font-bold uppercase text-white">
            Honest Held-Out Test Evaluation ({evalSummary.test_counts.known_images} Known +{" "}
            {evalSummary.test_counts.unknown_images} Unseen Unknowns)
          </h2>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
            {[
              { label: "Top-1 Acc", value: `${(closed.top1_accuracy * 100).toFixed(1)}%`, accent: "text-floodlight-cyan" },
              { label: "Top-3 Acc", value: `${(closed.top3_accuracy * 100).toFixed(1)}%`, accent: "text-floodlight-cyan" },
              { label: "Macro-F1", value: `${(closed.macro_f1 * 100).toFixed(1)}%`, accent: "text-white" },
              { label: "Open TAR", value: `${(openSet.true_acceptance_rate * 100).toFixed(1)}%`, accent: "text-emerald-400" },
              { label: "Open FAR", value: `${(openSet.false_acceptance_rate * 100).toFixed(1)}%`, accent: "text-red-400" },
              { label: "Open FRR", value: `${(openSet.false_rejection_rate * 100).toFixed(1)}%`, accent: "text-saffron" },
              { label: "Unk AUROC", value: openSet.unknown_detection_auroc.toFixed(3), accent: "text-gold" },
              {
                label: "Latency",
                value: latency?.total_ms_mean ? `${latency.total_ms_mean.toFixed(0)} ms` : "N/A",
                accent: latency?.target_under_500ms ? "text-emerald-400" : "text-saffron",
              },
            ].map((m) => (
              <div key={m.label} className="rounded-lg border border-blue-300/20 bg-stadium-panel p-3">
                <p className="text-[11px] uppercase tracking-wider text-slate-400">{m.label}</p>
                <p className={`mt-1 font-display text-2xl font-bold tabular-nums ${m.accent}`}>{m.value}</p>
              </div>
            ))}
          </div>

          {latency && (
            <div className="rounded-lg border border-blue-300/20 bg-stadium-panel px-4 py-3 text-xs text-slate-300 flex flex-wrap gap-4">
              <span className="font-mono text-gold">LATENCY BREAKDOWN (det_size={latency.det_size}):</span>
              <span className="font-mono">Detection: {latency.detection_ms_mean} ms</span>
              <span className="font-mono">Alignment+Embed: {latency.embedding_ms_mean} ms</span>
              <span className="font-mono">FAISS Match: {latency.matching_ms_mean} ms</span>
              <span className="font-mono">Mean Total: {latency.total_ms_mean} ms (p95: {latency.total_ms_p95} ms)</span>
            </div>
          )}
        </section>
      )}

      {/* Recharts Visualizations: Similarity Distribution, Threshold Curve, Classifier Comparison */}
      {evalSummary && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-4">
            <h3 className="font-display text-lg font-bold uppercase text-white">
              Same-Player vs Unknown Cosine Similarity
            </h3>
            <p className="mb-3 text-xs text-slate-400">
              Separability between held-out Indian player faces and unseen non-Indian unknowns
            </p>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={evalSummary.similarity_distributions}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="bin_mid" stroke="#94A3B8" fontSize={11} />
                  <YAxis stroke="#94A3B8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: "#0B1730", borderColor: "#00D4FF", fontSize: "12px" }} />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar dataKey="same_player" name="Same Player (Known)" fill="#00D4FF" />
                  <Bar dataKey="different_player" name="Different Identity (Unknown)" fill="#B91C1C" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-4">
            <h3 className="font-display text-lg font-bold uppercase text-white">
              Threshold Trade-Off Curve (FAR vs FRR)
            </h3>
            <p className="mb-3 text-xs text-slate-400">
              Measured on validation known + validation-unknown identities
            </p>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={evalSummary.threshold_curve}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="threshold" stroke="#94A3B8" fontSize={11} />
                  <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 1]} />
                  <Tooltip contentStyle={{ backgroundColor: "#0B1730", borderColor: "#00D4FF", fontSize: "12px" }} />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Line type="monotone" dataKey="far" name="False Accept Rate (FAR)" stroke="#B91C1C" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="frr" name="False Reject Rate (FRR)" stroke="#00D4FF" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="open_set_balanced_acc" name="Balanced Open-Set Acc" stroke="#FFD166" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Classifier Comparison Table */}
          <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-4 lg:col-span-2">
            <h3 className="mb-3 font-display text-lg font-bold uppercase text-white">
              Classifier Comparison (Leakage-Safe Validation Split)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-blue-300/20 text-slate-400 uppercase font-mono">
                    <th className="py-2 pr-4">Model / Approach</th>
                    <th className="py-2 pr-4">Features</th>
                    <th className="py-2 pr-4">Val Top-1 Acc</th>
                    <th className="py-2 pr-4">Val Macro-F1</th>
                    <th className="py-2">Incremental Enrol</th>
                  </tr>
                </thead>
                <tbody>
                  {(evalSummary.classifier_comparisons_val || []).map((c: any) => (
                    <tr key={c.name} className="border-b border-blue-300/20/60 text-slate-200">
                      <td className="py-2.5 pr-4 font-semibold">{c.label}</td>
                      <td className="py-2.5 pr-4 font-mono text-slate-400">{c.features}</td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-floodlight-cyan">
                        {(c.val_top1_acc * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-gold">
                        {(c.val_macro_f1 * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5">
                        {c.supports_incremental_enrol ? (
                          <span className="rounded bg-turf-green/60 px-2 py-0.5 text-[11px] text-emerald-200">Yes</span>
                        ) : (
                          <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-400">Retrain needed</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Dataset Audit Breakdown & Per-Player Results */}
      {datasetSummary && (
        <section className="space-y-6 rounded-xl border border-blue-300/20 bg-stadium-panel p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 font-display text-2xl font-bold uppercase text-white">
              <Database className="h-5 w-5 text-saffron" />
              Dataset Audit &amp; Split Distribution
            </h2>
            <span className="font-mono text-xs text-slate-400">
              Scope: {datasetSummary.scope} • {datasetSummary.enrolled_players_count} enrolled •{" "}
              {datasetSummary.unknown_identities_count} unknown identities
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded border border-blue-300/20 bg-stadium-navy p-3">
              <p className="text-[11px] uppercase text-slate-400">Scanned Files</p>
              <p className="font-display text-2xl font-bold tabular-nums text-white">
                {datasetSummary.scanned_files_in_scope}
              </p>
            </div>
            <div className="rounded border border-blue-300/20 bg-stadium-navy p-3">
              <p className="text-[11px] uppercase text-slate-400">Usable Indian Crops</p>
              <p className="font-display text-2xl font-bold tabular-nums text-floodlight-cyan">
                {datasetSummary.total_usable_indian_images}
              </p>
            </div>
            <div className="rounded border border-blue-300/20 bg-stadium-navy p-3">
              <p className="text-[11px] uppercase text-slate-400">Duplicates Excluded</p>
              <p className="font-display text-2xl font-bold tabular-nums text-saffron">
                {datasetSummary.quality_status_counts?.duplicate_excluded || 0}
              </p>
            </div>
            <div className="rounded border border-blue-300/20 bg-stadium-navy p-3">
              <p className="text-[11px] uppercase text-slate-400">Multi-Face Flagged</p>
              <p className="font-display text-2xl font-bold tabular-nums text-gold">
                {datasetSummary.face_status_counts?.multi_face_flagged || 0}
              </p>
            </div>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perPlayerChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="name" stroke="#94A3B8" fontSize={10} interval={0} angle={-25} textAnchor="end" height={60} />
                <YAxis stroke="#94A3B8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0B1730", borderColor: "#00D4FF", fontSize: "12px" }} />
                <Bar dataKey="usable_images" name="Usable Aligned Faces" fill="#0B4EA2" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Filterable Per-Player Evaluation Table */}
          {evalSummary && (
            <div>
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-display text-lg font-bold uppercase text-white">
                  Per-Player Test Classification Metrics
                </h3>
                <input
                  type="text"
                  value={cmSearch}
                  onChange={(e) => setCmSearch(e.target.value)}
                  placeholder="Filter player..."
                  className="rounded border border-blue-300/25 bg-stadium-navy px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-floodlight-cyan focus:outline-none"
                />
              </div>
              <div className="max-h-72 overflow-y-auto rounded border border-blue-300/20">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-stadium-navy text-slate-400 uppercase font-mono">
                    <tr>
                      <th className="p-2.5">Player</th>
                      <th className="p-2.5">Precision</th>
                      <th className="p-2.5">Recall</th>
                      <th className="p-2.5">F1</th>
                      <th className="p-2.5">Test Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPlayers.map((p: any) => (
                      <tr key={p.slug} className="border-t border-blue-300/20/70 text-slate-200">
                        <td className="p-2.5 font-medium">{p.name}</td>
                        <td className="p-2.5 font-mono tabular-nums">{(p.precision * 100).toFixed(1)}%</td>
                        <td className="p-2.5 font-mono tabular-nums">{(p.recall * 100).toFixed(1)}%</td>
                        <td className="p-2.5 font-mono tabular-nums text-floodlight-cyan">
                          {(p.f1 * 100).toFixed(1)}%
                        </td>
                        <td className="p-2.5 font-mono tabular-nums">{p.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Most Confused Pairs */}
          {evalSummary?.most_confused_pairs?.length > 0 && (
            <div className="rounded-lg border border-blue-300/20 bg-stadium-navy p-4">
              <h3 className="mb-2 font-display text-lg font-bold uppercase text-gold">
                Most-Confused Test Pairs ({evalSummary.most_confused_pairs.length} total errors across 191 test images)
              </h3>
              <div className="flex flex-wrap gap-2">
                {evalSummary.most_confused_pairs.map((pair: any, idx: number) => (
                  <span
                    key={idx}
                    className="rounded border border-blue-300/25 bg-stadium-panel px-3 py-1 text-xs text-slate-200"
                  >
                    {pair.actual_name} <span className="text-saffron">→</span> {pair.predicted_name}{" "}
                    <span className="font-mono text-slate-400">({pair.count})</span>
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Offline Matplotlib/Seaborn Plots */}
          <div>
            <h3 className="mb-3 font-display text-lg font-bold uppercase text-white">
              Generated Offline Diagnostic Plots
            </h3>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {["model_comparison.png", "similarity_distributions.png", "threshold_curve.png", "confusion_matrix.png"].map((plot) => (
                <div key={plot} className="overflow-hidden rounded-lg border border-blue-300/20 bg-stadium-navy p-2">
                  <img
                    src={mediaUrl(`/api/artifacts/plots/${plot}`)}
                    alt={plot}
                    className="w-full rounded object-contain"
                  />
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Protected Admin Enrolment Form */}
      <section id="enrol" className="rounded-xl border border-blue-300/25/80 bg-stadium-panel p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="font-mono text-xs uppercase tracking-wider text-floodlight-cyan">
              Protected Index Management
            </p>
            <h2 className="flex items-center gap-2 font-display text-2xl font-bold uppercase text-white">
              <Lock className="h-5 w-5 text-gold" />
              Admin Player Enrolment
            </h2>
          </div>
          <span className="rounded border border-blue-300/25 bg-stadium-navy px-2.5 py-1 font-mono text-[11px] text-slate-300">
            Requires X-Admin-Token
          </span>
        </div>

        <form onSubmit={handleEnrolSubmit} className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-300">Admin Token</label>
            <input
              type="password"
              value={adminToken}
              onChange={(e) => setAdminToken(e.target.value)}
              placeholder="ADMIN_ENROL_TOKEN from .env"
              className="w-full rounded border border-blue-300/25 bg-stadium-navy px-3 py-2 text-sm text-white focus:border-floodlight-cyan focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-300">Player Name</label>
            <input
              type="text"
              value={enrolName}
              onChange={(e) => setEnrolName(e.target.value)}
              placeholder="e.g. Shubman Gill"
              required
              className="w-full rounded border border-blue-300/25 bg-stadium-navy px-3 py-2 text-sm text-white focus:border-floodlight-cyan focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-300">Playing Role</label>
            <select
              value={enrolRole}
              onChange={(e) => setEnrolRole(e.target.value)}
              className="w-full rounded border border-blue-300/25 bg-stadium-navy px-3 py-2 text-sm text-white focus:border-floodlight-cyan focus:outline-none"
            >
              <option>Batter</option>
              <option>Bowler</option>
              <option>All-Rounder</option>
              <option>Wicketkeeper</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-300">Squad Era</label>
            <select
              value={enrolEra}
              onChange={(e) => setEnrolEra(e.target.value)}
              className="w-full rounded border border-blue-300/25 bg-stadium-navy px-3 py-2 text-sm text-white focus:border-floodlight-cyan focus:outline-none"
            >
              <option>Current Squad</option>
              <option>Legends</option>
            </select>
          </div>

          <div className="md:col-span-2">
            <label className="mb-1 block text-xs font-semibold text-slate-300">
              Single-Face Reference Photos (JPG/PNG/WEBP, 1–20 files)
            </label>
            <input
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => setEnrolFiles(Array.from(e.target.files || []))}
              className="block w-full text-xs text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-electric-blue file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-blue-700"
            />
          </div>

          <div className="md:col-span-2 flex items-center gap-2">
            <input
              id="confirm-indian"
              type="checkbox"
              checked={confirmIndian}
              onChange={(e) => setConfirmIndian(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-stadium-navy accent-floodlight-cyan"
            />
            <label htmlFor="confirm-indian" className="text-xs text-slate-300">
              I confirm this enrolment is restricted to an Indian cricketer and images will pass quality &amp;
              duplicate gates.
            </label>
          </div>

          <div className="md:col-span-2">
            <BroadcastButton type="submit" disabled={enrolBusy}>
              <Upload className="h-4 w-4" />
              {enrolBusy ? "Validating & Indexing..." : "Enrol Player into FAISS Index"}
            </BroadcastButton>
          </div>
        </form>

        {enrolError && (
          <div className="mt-4 flex items-center gap-2 rounded border border-leather-red bg-leather-red/20 p-3 text-xs text-red-200">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{enrolError}</span>
          </div>
        )}

        {enrolResult && (
          <div className="mt-4 rounded border border-emerald-500/50 bg-emerald-950/40 p-4 text-xs text-emerald-100">
            <div className="flex items-center gap-2 font-bold uppercase text-emerald-300">
              <CheckCircle2 className="h-4 w-4" />
              <span>{enrolResult.message}</span>
            </div>
            <p className="mt-1 font-mono">
              Accepted: {enrolResult.images_accepted} • Rejected: {enrolResult.images_rejected} • Total Gallery:{" "}
              {enrolResult.total_gallery_vectors}
            </p>
            {enrolResult.warnings?.length > 0 && (
              <ul className="mt-2 space-y-0.5 text-amber-200">
                {enrolResult.warnings.map((w: string, i: number) => (
                  <li key={i}>• {w}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>

      {/* Academic Limitations & Responsible Use */}
      {modelInfo && (
        <section className="rounded-xl border border-blue-300/20 bg-stadium-panel p-5 text-xs leading-relaxed text-slate-300">
          <h2 className="mb-2 flex items-center gap-2 font-display text-xl font-bold uppercase text-white">
            <ShieldCheck className="h-5 w-5 text-emerald-400" />
            Methodology, Licensing &amp; Known Limitations
          </h2>
          <p className="mb-2">{modelInfo.licence_and_limitations.insightface_weights}</p>
          <p className="mb-3">{modelInfo.licence_and_limitations.dataset_provenance}</p>
          <ul className="space-y-1 text-slate-400">
            {modelInfo.licence_and_limitations.known_failure_modes.map((m: string, i: number) => (
              <li key={i}>• {m}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
};
