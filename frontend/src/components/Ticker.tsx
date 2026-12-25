import React, { useEffect, useState } from "react";
import { fetchTicker } from "../api/client";
import type { TickerItem } from "../types/api";
import { useReducedMotionPref } from "../hooks/useReducedMotion";

export const Ticker: React.FC = () => {
  const [items, setItems] = useState<TickerItem[]>([]);
  const reducedMotion = useReducedMotionPref();

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    let attempts = 0;

    const load = () => {
      fetchTicker()
        .then((data) => {
          if (!cancelled) setItems(data);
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

  if (items.length === 0) return null;

  const displayList = reducedMotion ? items.slice(0, 3) : [...items, ...items];

  return (
    <div
      className="ticker-wrap relative overflow-hidden border-b border-blue-300/20 bg-[#12254A] py-1.5 text-xs"
      aria-label="Broadcast Records Ticker"
    >
      <div className="mx-auto flex items-center">
        <div className="z-10 flex shrink-0 items-center gap-2 bg-saffron px-3 py-0.5 font-display text-xs font-extrabold uppercase tracking-wider text-slate-950">
          <span>MATCH WIRE</span>
        </div>
        <div className="flex-1 overflow-hidden">
          <div className={reducedMotion ? "flex flex-wrap gap-6 px-4" : "animate-ticker gap-8 px-4"}>
            {displayList.map((item, idx) => (
              <div key={`${item.id}-${idx}`} className="flex shrink-0 items-center gap-2 whitespace-nowrap">
                <span className="rounded bg-electric-blue/80 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-floodlight-cyan">
                  {item.category}
                </span>
                <span className="text-slate-100">{item.text}</span>
                <span className="text-slate-300">({item.source})</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
