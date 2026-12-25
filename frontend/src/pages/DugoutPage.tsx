import React, { useEffect, useState } from "react";
import { Search, SlidersHorizontal } from "lucide-react";
import { fetchPlayers } from "../api/client";
import { BroadcastButton } from "../components/BroadcastButton";
import { PlayerCard } from "../components/PlayerCard";
import type { PlayerListItem } from "../types/api";

const ROLES = ["All", "Batter", "Bowler", "All-Rounder", "Wicketkeeper"];
const ERAS = ["All", "Current Squad", "Legends"];
const TEAMS = ["All", "India", "International"];

export const DugoutPage: React.FC = () => {
  const [players, setPlayers] = useState<PlayerListItem[]>([]);
  const [total, setTotal] = useState(0);
  const [asOfNote, setAsOfNote] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [search, setSearch] = useState("");
  const [role, setRole] = useState("All");
  const [era, setEra] = useState("All");
  const [team, setTeam] = useState("All");
  const [sort, setSort] = useState("name_asc");
  const [page, setPage] = useState(1);
  const pageSize = 24;

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    fetchPlayers({ search, role, era, team, sort, page, page_size: pageSize })
      .then((res) => {
        if (cancelled) return;
        setPlayers(res.players);
        setTotal(res.total);
        setAsOfNote(res.as_of_note);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load players.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [search, role, era, team, sort, page]);

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="mx-auto max-w-7xl px-4 py-6">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-blue-300/20 pb-4">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-saffron">
            Registered Indian &amp; International Cricket Gallery
          </p>
          <h1 className="font-display text-3xl sm:text-4xl font-extrabold uppercase tracking-wide text-white">
            The Dugout ({total})
          </h1>
        </div>
        <p className="text-xs text-slate-300">{asOfNote || "Verified academic roster"}</p>
      </div>

      {/* Filters & Search Bar */}
      <div className="mb-6 flex flex-col gap-3 rounded-xl border border-blue-300/20 bg-stadium-panel p-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="relative w-full lg:w-64 shrink-0">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-300" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search player or country..."
            className="w-full rounded border border-blue-300/25 bg-stadium-navy py-2 pl-9 pr-3 text-sm text-white placeholder-slate-400 focus:border-floodlight-cyan focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <SlidersHorizontal className="mr-1 h-4 w-4 text-slate-300" />
          {ROLES.map((r) => (
            <button
              key={r}
              type="button"
              onClick={() => {
                setRole(r);
                setPage(1);
              }}
              className={`rounded px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                role === r
                  ? "bg-electric-blue text-white border border-floodlight-cyan/60"
                  : "bg-stadium-navy text-slate-200 border border-blue-300/20 hover:border-floodlight-cyan/40"
              }`}
            >
              {r}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-3 gap-2 shrink-0">
          <select
            aria-label="Filter by team"
            value={team}
            onChange={(e) => {
              setTeam(e.target.value);
              setPage(1);
            }}
            className="rounded border border-blue-300/25 bg-stadium-navy px-2.5 py-2 text-xs text-white focus:border-floodlight-cyan focus:outline-none"
          >
            {TEAMS.map((t) => (
              <option key={t} value={t}>
                Team: {t}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter by era"
            value={era}
            onChange={(e) => {
              setEra(e.target.value);
              setPage(1);
            }}
            className="rounded border border-blue-300/25 bg-stadium-navy px-2.5 py-2 text-xs text-white focus:border-floodlight-cyan focus:outline-none"
          >
            {ERAS.map((er) => (
              <option key={er} value={er}>
                Era: {er}
              </option>
            ))}
          </select>
          <select
            aria-label="Sort players"
            value={sort}
            onChange={(e) => setSort(e.target.value)}
            className="rounded border border-blue-300/25 bg-stadium-navy px-2.5 py-2 text-xs text-white focus:border-floodlight-cyan focus:outline-none"
          >
            <option value="name_asc">A → Z</option>
            <option value="name_desc">Z → A</option>
            <option value="refs_desc">Most Refs</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="mb-6 rounded-lg border border-leather-red bg-leather-red/20 p-4 text-sm text-red-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="h-64 animate-pulse rounded-lg border border-blue-300/20 bg-stadium-panel" />
          ))}
        </div>
      ) : players.length === 0 ? (
        <div className="rounded-xl border border-blue-300/20 bg-stadium-panel p-10 text-center">
          <p className="font-display text-2xl font-bold uppercase text-white">No Matching Players</p>
          <p className="mt-1 text-sm text-slate-400">Clear your search or filter criteria to inspect the full squad.</p>
          <BroadcastButton
            variant="secondary"
            className="mt-4"
            onClick={() => {
              setSearch("");
              setRole("All");
              setEra("All");
              setTeam("All");
            }}
          >
            Reset Filters
          </BroadcastButton>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {players.map((p, idx) => (
              <PlayerCard key={p.slug} player={p} index={idx} />
            ))}
          </div>

          {totalPages > 1 && (
            <div className="mt-8 flex items-center justify-center gap-3">
              <BroadcastButton
                variant="secondary"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                Previous
              </BroadcastButton>
              <span className="font-mono text-xs text-slate-300 tabular-nums">
                Page {page} of {totalPages}
              </span>
              <BroadcastButton
                variant="secondary"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              >
                Next
              </BroadcastButton>
            </div>
          )}
        </>
      )}
    </div>
  );
};
