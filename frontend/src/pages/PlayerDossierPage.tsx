import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { motion } from "framer-motion";
import { ArrowLeft, Award, Calendar, ExternalLink, Newspaper, Sparkles, Trophy } from "lucide-react";
import { fetchPlayerDossier, fetchPlayerNews, mediaUrl } from "../api/client";
import { StatsCharts } from "../components/StatsCharts";
import { useReducedMotionPref } from "../hooks/useReducedMotion";
import type { PlayerDossier, PlayerNewsResponse } from "../types/api";

const FORMATS = ["Test", "ODI", "T20I"] as const;

export const PlayerDossierPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const reducedMotion = useReducedMotionPref();
  const [dossier, setDossier] = useState<PlayerDossier | null>(null);
  const [news, setNews] = useState<PlayerNewsResponse | null>(null);
  const [activeTab, setActiveTab] = useState<(typeof FORMATS)[number]>("ODI");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    if (!id) return;
    setLoading(true);
    setError("");
    setImgFailed(false);

    fetchPlayerDossier(id)
      .then((data) => {
        setDossier(data);
        if (data.format_stats.length > 0) {
          const first = data.format_stats.find((s) => s.format_name === "ODI") || data.format_stats[0];
          if (FORMATS.includes(first.format_name as (typeof FORMATS)[number])) {
            setActiveTab(first.format_name as (typeof FORMATS)[number]);
          }
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load player dossier."))
      .finally(() => setLoading(false));

    fetchPlayerNews(id)
      .then(setNews)
      .catch(() => setNews(null));
  }, [id]);

  if (loading) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-10">
        <div className="h-64 animate-pulse rounded-xl border border-blue-300/20 bg-stadium-panel" />
      </div>
    );
  }

  if (error || !dossier) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-10">
        <div className="rounded-xl border border-leather-red bg-leather-red/20 p-6 text-red-100">
          <h1 className="font-display text-2xl font-bold uppercase">Dossier Unavailable</h1>
          <p className="mt-1 text-sm">{error || "Player not found."}</p>
          <Link to="/players" className="mt-4 inline-flex items-center gap-1.5 text-sm text-floodlight-cyan hover:underline">
            <ArrowLeft className="h-4 w-4" />
            Back to The Dugout
          </Link>
        </div>
      </div>
    );
  }

  const activeStat = dossier.format_stats.find((s) => s.format_name === activeTab);

  const valOrNA = (v: string | number | null | undefined): string => {
    if (v === null || v === undefined || v === "") return "Not available";
    return String(v);
  };

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 space-y-8">
      <div className="flex items-center justify-between">
        <Link
          to="/players"
          className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300 hover:text-floodlight-cyan"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Dugout
        </Link>
        <span className="font-mono text-xs text-slate-400">
          Stats as of {dossier.as_of}
          {dossier.source_url && (
            <>
              {" "}•{" "}
              <a
                href={dossier.source_url}
                target="_blank"
                rel="noreferrer"
                className="text-floodlight-cyan hover:underline"
              >
                Source Profile
              </a>
            </>
          )}
        </span>
      </div>

      {/* Hero Broadcast Lower-Third Banner */}
      <motion.section
        initial={reducedMotion ? undefined : { opacity: 0, y: 14 }}
        animate={reducedMotion ? undefined : { opacity: 1, y: 0 }}
        transition={{ duration: 0.3 }}
        className="relative overflow-hidden rounded-xl border border-blue-300/25 bg-gradient-to-br from-stadium-panel via-[#1C386B] to-stadium-navy p-6 shadow-broadcast"
      >
        <div className="grid grid-cols-1 gap-6 md:grid-cols-12 md:items-center">
          <div className="md:col-span-3">
            <div className="aspect-[4/4] overflow-hidden rounded-xl border-2 border-floodlight-cyan/60 bg-stadium-navy">
              {!imgFailed && dossier.portrait_url ? (
                <img
                  src={mediaUrl(dossier.portrait_url)}
                  alt={dossier.name}
                  onError={() => setImgFailed(true)}
                  className="h-full w-full object-cover object-top"
                />
              ) : (
                <div className="flex h-full w-full items-center justify-center text-slate-600">
                  <span className="font-display text-4xl font-bold">{dossier.name.slice(0, 2)}</span>
                </div>
              )}
            </div>
          </div>

          <div className="md:col-span-9 space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              {dossier.jersey_number !== "Not available" && (
                <span className="rounded bg-gold px-2.5 py-0.5 font-display text-sm font-extrabold text-slate-950">
                  JERSEY #{dossier.jersey_number}
                </span>
              )}
              <span className="rounded border border-floodlight-cyan/50 bg-electric-blue/50 px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wider text-floodlight-cyan">
                {dossier.role}
              </span>
              <span className="rounded border border-saffron/40 bg-saffron/15 px-2.5 py-0.5 text-xs font-semibold uppercase text-saffron">
                {dossier.country}
              </span>
              <span className="rounded border border-blue-300/25 bg-stadium-navy px-2.5 py-0.5 text-xs font-semibold uppercase text-slate-200">
                {dossier.era}
              </span>
              <span className="rounded border border-blue-300/25 bg-stadium-navy px-2.5 py-0.5 font-mono text-xs text-slate-300">
                {dossier.reference_image_count} indexed face refs
              </span>
            </div>

            <div>
              <h1 className="font-display text-4xl sm:text-5xl font-extrabold uppercase tracking-wide text-white">
                {dossier.name}
              </h1>
              {dossier.full_name !== dossier.name && (
                <p className="text-sm text-slate-300">{dossier.full_name}</p>
              )}
            </div>

            <p className="max-w-3xl text-sm leading-relaxed text-slate-200">{dossier.bio}</p>

            <div className="grid grid-cols-1 gap-3 border-t border-blue-300/25/70 pt-3 text-xs sm:grid-cols-3">
              <div>
                <span className="text-slate-400">Batting: </span>
                <span className="font-medium text-white">{dossier.batting_style}</span>
              </div>
              <div>
                <span className="text-slate-400">Bowling: </span>
                <span className="font-medium text-white">{dossier.bowling_style}</span>
              </div>
              <div>
                <span className="text-slate-400">Born: </span>
                <span className="font-medium text-white">{dossier.born}</span>
              </div>
            </div>
          </div>
        </div>
      </motion.section>

      {/* Format Tabs (Test / ODI / T20I) */}
      <section className="rounded-xl border border-blue-300/20 bg-stadium-panel p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-blue-300/20 pb-3">
          <div className="flex items-center gap-2">
            {FORMATS.map((fmt) => {
              const hasFmt = dossier.format_stats.some((s) => s.format_name === fmt);
              const isActive = activeTab === fmt;
              return (
                <button
                  key={fmt}
                  type="button"
                  onClick={() => setActiveTab(fmt)}
                  className={`rounded-md px-4 py-1.5 font-display text-lg font-bold uppercase tracking-wider transition-colors ${
                    isActive
                      ? "bg-electric-blue text-white border border-floodlight-cyan/70"
                      : hasFmt
                      ? "bg-stadium-navy text-slate-300 border border-blue-300/25 hover:border-slate-500"
                      : "bg-stadium-navy/50 text-slate-500 border border-blue-300/20"
                  }`}
                >
                  {fmt}
                </button>
              );
            })}
          </div>
          {activeStat && (
            <span className="font-mono text-xs text-slate-400">
              {activeTab} stats as of {activeStat.as_of}
              {activeStat.source_url && (
                <>
                  {" "}•{" "}
                  <a href={activeStat.source_url} target="_blank" rel="noreferrer" className="text-floodlight-cyan hover:underline">
                    Source
                  </a>
                </>
              )}
            </span>
          )}
        </div>

        {!activeStat ? (
          <div className="rounded-lg border border-blue-300/20 bg-stadium-navy p-6 text-sm text-slate-400">
            No international {activeTab} appearances recorded for {dossier.name}.
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
            {[
              { label: "Matches", value: valOrNA(activeStat.matches) },
              { label: "Innings", value: valOrNA(activeStat.innings) },
              { label: "Runs", value: activeStat.runs !== null ? activeStat.runs.toLocaleString() : "Not available" },
              { label: "Highest", value: valOrNA(activeStat.highest_score) },
              { label: "Bat Avg", value: valOrNA(activeStat.batting_avg) },
              { label: "Strike Rate", value: valOrNA(activeStat.strike_rate) },
              { label: "100s / 50s", value: activeStat.hundreds !== null || activeStat.fifties !== null ? `${activeStat.hundreds ?? 0} / ${activeStat.fifties ?? 0}` : "Not available" },
              { label: "Wickets", value: valOrNA(activeStat.wickets) },
              { label: "Best Bowling", value: valOrNA(activeStat.best_bowling) },
              { label: "Bowl Avg", value: valOrNA(activeStat.bowling_avg) },
              { label: "Economy", value: valOrNA(activeStat.economy) },
              { label: "Catches / St", value: `${activeStat.catches ?? 0} / ${activeStat.stumpings ?? 0}` },
            ].map((cell) => (
              <div key={cell.label} className="rounded-lg border border-blue-300/20 bg-stadium-navy p-3">
                <p className="text-[11px] uppercase tracking-wider text-slate-400">{cell.label}</p>
                <p className="mt-1 font-display text-2xl font-bold tabular-nums text-white">{cell.value}</p>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Recharts Bar & Radar Format Comparison */}
      <StatsCharts formatStats={dossier.format_stats} />

      {/* Signature Records & Personal Best Moments Timeline */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="rounded-xl border border-blue-300/20 bg-stadium-panel p-5 lg:col-span-6">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="flex items-center gap-2 font-display text-2xl font-bold uppercase text-gold">
              <Trophy className="h-5 w-5" />
              Signature Records
            </h2>
            <span className="font-mono text-[11px] text-slate-400">As of {dossier.as_of}</span>
          </div>
          {dossier.records.length === 0 ? (
            <p className="text-sm text-slate-400">No curated records listed in seed database yet.</p>
          ) : (
            <div className="space-y-3">
              {dossier.records.map((rec, i) => (
                <div key={i} className="rounded-lg border border-blue-300/20 bg-stadium-navy p-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="rounded bg-electric-blue/60 px-2 py-0.5 font-mono text-[10px] font-bold text-floodlight-cyan">
                      {rec.format_name}
                    </span>
                    <span className="font-mono text-xs text-gold">{rec.year}</span>
                  </div>
                  <h3 className="mt-1.5 font-semibold text-white">{rec.title}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-slate-300">{rec.detail}</p>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="rounded-xl border border-blue-300/20 bg-stadium-panel p-5 lg:col-span-6">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="flex items-center gap-2 font-display text-2xl font-bold uppercase text-floodlight-cyan">
              <Sparkles className="h-5 w-5" />
              Personal Best Moments Timeline
            </h2>
            <span className="font-mono text-[11px] text-slate-400">As of {dossier.as_of}</span>
          </div>
          {dossier.moments.length === 0 ? (
            <p className="text-sm text-slate-400">No timeline moments recorded for this profile yet.</p>
          ) : (
            <div className="relative space-y-4 border-l-2 border-electric-blue pl-4">
              {dossier.moments.map((m, i) => (
                <div key={i} className="relative rounded-lg border border-blue-300/20 bg-stadium-navy p-3.5">
                  <span className="absolute -left-[23px] top-4 h-3 w-3 rounded-full border-2 border-stadium-navy bg-gold" />
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="flex items-center gap-1 font-mono font-bold text-gold">
                      <Calendar className="h-3.5 w-3.5" />
                      {m.year} • {m.format_name}
                    </span>
                    <span className="text-slate-400">
                      vs {m.opponent} ({m.venue})
                    </span>
                  </div>
                  <h3 className="mt-1 font-semibold text-white">{m.title}</h3>
                  <p className="mt-1 text-xs text-slate-300">{m.description}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Latest News Feed */}
      <section className="rounded-xl border border-blue-300/20 bg-stadium-panel p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 font-display text-2xl font-bold uppercase text-white">
            <Newspaper className="h-5 w-5 text-saffron" />
            Latest News &amp; Coverage
          </h2>
          {news && (
            <span className="font-mono text-xs text-slate-400">
              Feed: {news.cache_status}
            </span>
          )}
        </div>

        {!news || news.items.length === 0 ? (
          <p className="text-sm text-slate-400">Loading headlines...</p>
        ) : (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {news.items.map((item, idx) => (
              <a
                key={idx}
                href={item.url}
                target="_blank"
                rel="noreferrer"
                className="flex flex-col justify-between rounded-lg border border-blue-300/20 bg-stadium-navy p-4 transition-colors hover:border-floodlight-cyan/60"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
                    <span className="font-semibold text-saffron">{item.source}</span>
                    <span className="font-mono">{item.published_at}</span>
                  </div>
                  <p className="mt-1.5 text-sm font-medium text-white">{item.headline}</p>
                </div>
                <div className="mt-3 flex items-center justify-between text-xs text-floodlight-cyan">
                  <span>{item.is_fallback ? "Dated Fallback Link" : "Read Coverage"}</span>
                  <ExternalLink className="h-3.5 w-3.5" />
                </div>
              </a>
            ))}
          </div>
        )}
      </section>
    </div>
  );
};
