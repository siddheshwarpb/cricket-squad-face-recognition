import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FormatStat } from "../types/api";

interface StatsChartsProps {
  formatStats: FormatStat[];
}

export const StatsCharts: React.FC<StatsChartsProps> = ({ formatStats }) => {
  if (!formatStats || formatStats.length === 0) {
    return (
      <div className="rounded-lg border border-blue-300/20 bg-stadium-panel p-6 text-sm text-slate-400">
        Format statistics are not available for visual comparison.
      </div>
    );
  }

  // Compare like with like across formats that actually exist for this player
  const barData = formatStats.map((s) => ({
    format: s.format_name,
    Matches: s.matches ?? 0,
    Runs: s.runs ?? 0,
    Wickets: s.wickets ?? 0,
    BatAvg: s.batting_avg ?? 0,
  }));

  const hasBatting = formatStats.some((s) => (s.runs ?? 0) > 0);
  const hasBowling = formatStats.some((s) => (s.wickets ?? 0) > 0);

  // Build normalized radar profile (0-100 scaled sensibly against cricket benchmarks, labeled clearly)
  const maxMatches = Math.max(1, ...formatStats.map((s) => s.matches ?? 0));
  const maxRuns = Math.max(1, ...formatStats.map((s) => s.runs ?? 0));
  const maxWkts = Math.max(1, ...formatStats.map((s) => s.wickets ?? 0));

  const radarMetrics = [
    {
      metric: "Experience",
      ...Object.fromEntries(
        formatStats.map((s) => [s.format_name, Math.min(100, Math.round(((s.matches ?? 0) / Math.max(50, maxMatches)) * 100))])
      ),
    },
    {
      metric: "Run Volume",
      ...Object.fromEntries(
        formatStats.map((s) => [s.format_name, Math.min(100, Math.round(((s.runs ?? 0) / Math.max(1000, maxRuns)) * 100))])
      ),
    },
    {
      metric: "Bat Avg",
      ...Object.fromEntries(
        formatStats.map((s) => [s.format_name, Math.min(100, Math.round(((s.batting_avg ?? 0) / 60) * 100))])
      ),
    },
    {
      metric: "Wicket Threat",
      ...Object.fromEntries(
        formatStats.map((s) => [s.format_name, Math.min(100, Math.round(((s.wickets ?? 0) / Math.max(50, maxWkts)) * 100))])
      ),
    },
    {
      metric: "50+/100s",
      ...Object.fromEntries(
        formatStats.map((s) => [
          s.format_name,
          Math.min(100, Math.round((((s.hundreds ?? 0) * 2 + (s.fifties ?? 0)) / 40) * 100)),
        ])
      ),
    },
  ];

  const fmtColors: Record<string, string> = {
    Test: "#FFD166",
    ODI: "#00D4FF",
    T20I: "#FF9933",
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      {/* Cross-format Bar Chart */}
      <div className="rounded-lg border border-blue-300/20 bg-stadium-panel p-4">
        <h3 className="font-display text-lg font-bold uppercase tracking-wide text-white">
          Format Output Comparison
        </h3>
        <p className="mb-3 text-xs text-slate-400">
          Comparing only formats played by this cricketer ({formatStats.map((f) => f.format_name).join(", ")})
        </p>
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={barData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
              <XAxis dataKey="format" stroke="#94A3B8" fontSize={12} />
              <YAxis stroke="#94A3B8" fontSize={12} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0B1730",
                  borderColor: "#00D4FF",
                  color: "#F8FAFC",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              {hasBatting && <Bar dataKey="Runs" fill="#00D4FF" radius={[4, 4, 0, 0]} />}
              {hasBowling && <Bar dataKey="Wickets" fill="#FF9933" radius={[4, 4, 0, 0]} />}
              <Bar dataKey="Matches" fill="#0B4EA2" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Multi-Format Radar */}
      <div className="rounded-lg border border-blue-300/20 bg-stadium-panel p-4">
        <h3 className="font-display text-lg font-bold uppercase tracking-wide text-white">
          Multi-Format Impact Profile
        </h3>
        <p className="mb-3 text-xs text-slate-400">
          Normalized 0–100 index across active formats (capped at format benchmarks)
        </p>
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <RadarChart data={radarMetrics}>
              <PolarGrid stroke="#1E293B" />
              <PolarAngleAxis dataKey="metric" stroke="#CBD5E1" fontSize={11} />
              <PolarRadiusAxis angle={30} domain={[0, 100]} tick={false} axisLine={false} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0B1730",
                  borderColor: "#00D4FF",
                  color: "#F8FAFC",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              {formatStats.map((s) => (
                <Radar
                  key={s.format_name}
                  name={s.format_name}
                  dataKey={s.format_name}
                  stroke={fmtColors[s.format_name] || "#00D4FF"}
                  fill={fmtColors[s.format_name] || "#00D4FF"}
                  fillOpacity={0.22}
                />
              ))}
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
