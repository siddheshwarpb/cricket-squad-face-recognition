import React, { useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { Camera, ChevronRight } from "lucide-react";
import type { PlayerListItem } from "../types/api";
import { mediaUrl } from "../api/client";
import { useReducedMotionPref } from "../hooks/useReducedMotion";

interface PlayerCardProps {
  player: PlayerListItem;
  index?: number;
}

export const PlayerCard: React.FC<PlayerCardProps> = ({ player, index = 0 }) => {
  const reducedMotion = useReducedMotionPref();
  const [imgFailed, setImgFailed] = useState(false);

  const roleBadge = {
    Batter: "bg-electric-blue/80 text-floodlight-cyan border-floodlight-cyan/40",
    Bowler: "bg-emerald-950/90 text-emerald-300 border-emerald-500/40",
    "All-Rounder": "bg-amber-950/90 text-gold border-gold/40",
    Wicketkeeper: "bg-orange-950/90 text-saffron border-saffron/40",
  }[player.role] || "bg-slate-800 text-slate-300 border-slate-600";

  return (
    <motion.div
      initial={reducedMotion ? undefined : { opacity: 0, y: 14 }}
      animate={reducedMotion ? undefined : { opacity: 1, y: 0 }}
      transition={{ duration: 0.25, delay: Math.min(index * 0.03, 0.3) }}
      whileHover={reducedMotion ? undefined : { y: -4, rotateX: 2, rotateY: -2 }}
      style={{ transformPerspective: 900 }}
    >
      <Link
        to={`/player/${player.slug}`}
        data-cursor="bat"
        className="group block overflow-hidden rounded-lg border border-blue-300/20 bg-stadium-panel transition-colors hover:border-floodlight-cyan/70 hover:shadow-scan focus:outline-none focus-visible:ring-2 focus-visible:ring-floodlight-cyan"
      >
        <div className="relative aspect-[4/3] w-full overflow-hidden bg-stadium-navy">
          {!imgFailed && player.portrait_url ? (
            <img
              src={mediaUrl(player.portrait_url)}
              alt={player.name}
              loading="lazy"
              onError={() => setImgFailed(true)}
              className="h-full w-full object-cover object-top transition-transform duration-300 group-hover:scale-105"
            />
          ) : (
            <div className="flex h-full w-full items-center justify-center bg-stadium-elevated text-slate-500">
              {/* Neutral silhouette placeholder */}
              <svg viewBox="0 0 64 64" className="h-20 w-20 opacity-40" fill="currentColor">
                <circle cx="32" cy="22" r="12" />
                <path d="M12 56c0-11 9-18 20-18s20 7 20 18z" />
              </svg>
            </div>
          )}

          {/* Jersey & Era Pill */}
          <div className="absolute left-2 top-2 flex items-center gap-1.5">
            {player.jersey_number !== "Not available" && (
              <span className="rounded bg-stadium-navy/90 px-2 py-0.5 font-display text-xs font-bold text-gold border border-gold/40">
                #{player.jersey_number}
              </span>
            )}
            <span className="rounded bg-stadium-navy/85 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-slate-200 border border-slate-700">
              {player.era}
            </span>
          </div>

          {player.is_core_15 ? (
            <span className="absolute right-2 top-2 rounded bg-saffron px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase text-slate-950">
              CORE 15
            </span>
          ) : (
            <span className="absolute right-2 top-2 rounded bg-stadium-navy/90 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-floodlight-cyan border border-floodlight-cyan/40">
              {player.country}
            </span>
          )}
        </div>

        <div className="p-3.5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-xl font-bold uppercase tracking-wide text-white group-hover:text-floodlight-cyan transition-colors">
                {player.name}
              </h3>
              <span className={`mt-1 inline-block rounded border px-2 py-0.5 text-[11px] font-semibold ${roleBadge}`}>
                {player.role}
              </span>
            </div>
            <ChevronRight className="mt-1 h-4 w-4 text-slate-500 group-hover:translate-x-0.5 group-hover:text-floodlight-cyan transition-all" />
          </div>

          <div className="mt-3 flex items-center justify-between border-t border-slate-800 pt-2.5 text-xs text-slate-400">
            <span className="flex items-center gap-1 font-mono">
              <Camera className="h-3.5 w-3.5 text-floodlight-cyan" />
              <span className="tabular-nums text-slate-200">{player.reference_image_count}</span> refs
            </span>
            <span className="truncate max-w-[140px]">
              {player.batting_style !== "Not available" ? player.batting_style : "Profile seeded"}
            </span>
          </div>
        </div>
      </Link>
    </motion.div>
  );
};
