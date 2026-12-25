import React from "react";
import { NavLink } from "react-router-dom";
import { Activity, BarChart3, Crosshair, Users } from "lucide-react";

interface ScorebugNavbarProps {
  engineReady: boolean;
  enrolledCount: number;
}

export const ScorebugNavbar: React.FC<ScorebugNavbarProps> = ({
  engineReady,
  enrolledCount,
}) => {
  const navClass = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-1.5 px-3 py-1.5 rounded text-xs sm:text-sm font-semibold uppercase tracking-wider transition-colors ${
      isActive
        ? "bg-electric-blue text-white border border-floodlight-cyan/70 shadow-scan"
        : "text-slate-200 hover:text-white hover:bg-stadium-elevated border border-transparent"
    }`;

  return (
    <header className="sticky top-0 z-40 border-b border-blue-300/20 bg-stadium-navy/95 backdrop-blur-sm">
      {/* Main scorebug navigation */}
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        <NavLink to="/" className="flex items-center gap-3 group">
          <div className="flex h-9 items-center rounded bg-electric-blue px-2.5 border border-floodlight-cyan/60 lower-third-clip">
            <span className="font-display text-xl font-extrabold tracking-wider text-white">
              PAVILION <span className="text-floodlight-cyan">AI</span>
            </span>
          </div>
          <div className="hidden md:block">
            <p className="font-display text-xs font-bold uppercase tracking-[0.2em] text-gold">
              See the face. Know the player.
            </p>
            <p className="text-[11px] text-slate-300">Wankhede Broadcast Analytics</p>
          </div>
        </NavLink>

        <nav className="flex flex-wrap items-center gap-1.5" aria-label="Main Navigation">
          <NavLink to="/" end className={navClass}>
            <Crosshair className="h-4 w-4 text-floodlight-cyan" />
            <span>Third Umpire</span>
          </NavLink>
          <NavLink to="/players" className={navClass}>
            <Users className="h-4 w-4 text-saffron" />
            <span>Dugout</span>
          </NavLink>
          <NavLink to="/insights" className={navClass}>
            <BarChart3 className="h-4 w-4 text-gold" />
            <span>Model Insights</span>
          </NavLink>
          <NavLink
            to="/insights#enrol"
            className="hidden lg:inline-flex items-center gap-1 rounded border border-blue-300/25 bg-stadium-panel px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:border-floodlight-cyan/50 hover:text-white"
          >
            <Activity className="h-3.5 w-3.5 text-floodlight-cyan" />
            <span>Enrol</span>
          </NavLink>
          <span
            className={`ml-1 hidden sm:inline-flex items-center rounded border border-blue-300/20 bg-stadium-panel px-2.5 py-1.5 font-mono text-[11px] ${
              engineReady ? "text-emerald-300" : "text-amber-300"
            }`}
          >
            ● ENGINE: {engineReady ? `READY (${enrolledCount})` : "CHECKING..."}
          </span>
        </nav>
      </div>
    </header>
  );
};
