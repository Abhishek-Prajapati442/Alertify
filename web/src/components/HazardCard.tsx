"use client";

import React, { useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronUp,
  CloudRain,
  Mountain,
  TrendingDown,
  TrendingUp,
  Wind,
} from "lucide-react";
import type { HazardKey, HazardRiskResult, RiskLevel } from "@/lib/types";

const HAZARD_META: Record<
  HazardKey,
  { title: string; subtitle: string; icon: React.ComponentType<{ className?: string }> }
> = {
  earthquake: {
    title: "Earthquake",
    subtitle: "30-day probabilistic M5+ score (100 km)",
    icon: Activity,
  },
  flood: {
    title: "Flood",
    subtitle: "7-day hydrological risk estimate",
    icon: CloudRain,
  },
  cyclone: {
    title: "Cyclone",
    subtitle: "7-day tropical track risk (~300 km)",
    icon: Wind,
  },
  landslide: {
    title: "Landslide",
    subtitle: "7-day terrain & rainfall risk (~10 km)",
    icon: Mountain,
  },
};

function getRiskStyles(level: RiskLevel) {
  switch (level) {
    case "Very Low":
      return {
        stroke: "#10b981",
        badge: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300",
        ringText: "text-emerald-600 dark:text-emerald-400",
      };
    case "Low":
      return {
        stroke: "#0ea5e9",
        badge: "bg-sky-100 text-sky-800 dark:bg-sky-950/70 dark:text-sky-300",
        ringText: "text-sky-600 dark:text-sky-400",
      };
    case "Medium":
      return {
        stroke: "#f59e0b",
        badge: "bg-amber-100 text-amber-800 dark:bg-amber-950/70 dark:text-amber-300",
        ringText: "text-amber-600 dark:text-amber-400",
      };
    case "High":
      return {
        stroke: "#f97316",
        badge: "bg-orange-100 text-orange-800 dark:bg-orange-950/70 dark:text-orange-300",
        ringText: "text-orange-600 dark:text-orange-400",
      };
    case "Very High":
      return {
        stroke: "#ef4444",
        badge: "bg-rose-100 text-rose-800 dark:bg-rose-950/70 dark:text-rose-300",
        ringText: "text-rose-600 dark:text-rose-400",
      };
  }
}

function formatContextKey(key: string): string {
  return key
    .replace(/_/g, " ")
    .replace(/\bmm\b/i, "(mm)")
    .replace(/\bkmh\b/i, "(km/h)")
    .replace(/\bm3s\b/i, "(m³/s)")
    .replace(/\bkm\b/i, "(km)")
    .replace(/\bdeg\b/i, "(°)")
    .replace(/\bhpa\b/i, "(hPa)")
    .replace(/\bc\b$/i, "(°C)");
}

export function HazardCard({
  hazardKey,
  data,
}: {
  hazardKey: HazardKey;
  data: HazardRiskResult;
}) {
  const [expanded, setExpanded] = useState(false);
  const meta = HAZARD_META[hazardKey];
  const Icon = meta.icon;
  const styles = getRiskStyles(data.risk_level);

  const pct = Math.max(0, Math.min(100, data.risk_percent));
  const radius = 32;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference - (pct / 100) * circumference;

  return (
    <article className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition hover:shadow-md dark:border-slate-800 dark:bg-slate-900">
      <div>
        {/* Header & Gauge */}
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded-lg bg-slate-100 p-2 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                <Icon className="h-4 w-4" />
              </span>
              <div>
                <h3 className="text-base font-bold text-slate-900 dark:text-white">
                  {meta.title}
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">{meta.subtitle}</p>
              </div>
            </div>
            <div className="mt-3">
              <span
                className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ${styles.badge}`}
              >
                {data.risk_level} Risk Estimate
              </span>
            </div>
          </div>

          <div className="relative flex h-20 w-20 shrink-0 items-center justify-center">
            <svg className="h-20 w-20 -rotate-90" viewBox="0 0 80 80">
              <circle
                cx="40"
                cy="40"
                r={radius}
                fill="none"
                strokeWidth="7"
                className="stroke-slate-100 dark:stroke-slate-800"
              />
              <circle
                cx="40"
                cy="40"
                r={radius}
                fill="none"
                strokeWidth="7"
                strokeLinecap="round"
                stroke={styles.stroke}
                strokeDasharray={circumference}
                strokeDashoffset={dashOffset}
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <span className={`text-sm font-extrabold ${styles.ringText}`}>
                {pct.toFixed(1)}%
              </span>
            </div>
          </div>
        </div>

        {/* Horizon Note */}
        <p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600 dark:bg-slate-800/60 dark:text-slate-300">
          {data.horizon_note}
        </p>

        {/* Top 3 SHAP Factors */}
        <div className="mt-4">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Top Contributing Factors (SHAP)
          </h4>
          <ul className="mt-2 space-y-1.5">
            {data.top_factors.slice(0, 3).map((factor, idx) => {
              const inc = factor.direction === "increases_risk";
              return (
                <li
                  key={`${factor.label}-${idx}`}
                  className="flex items-start justify-between gap-2 text-xs text-slate-700 dark:text-slate-200"
                >
                  <span className="flex items-start gap-1.5">
                    {inc ? (
                      <TrendingUp className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-500" />
                    ) : (
                      <TrendingDown className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500" />
                    )}
                    <span>{factor.label}</span>
                  </span>
                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                      inc
                        ? "bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300"
                        : "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                    }`}
                  >
                    {inc ? "+risk" : "-risk"}
                  </span>
                </li>
              );
            })}
          </ul>
        </div>
      </div>

      {/* Expandable Live Context */}
      <div className="mt-4 border-t border-slate-100 pt-3 dark:border-slate-800">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex w-full items-center justify-between text-xs font-medium text-blue-600 hover:text-blue-700 dark:text-blue-400 dark:hover:text-blue-300"
        >
          <span>{expanded ? "Hide live context" : "Show live context & confidence"}</span>
          {expanded ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>

        {expanded && (
          <div className="mt-2.5 space-y-2 text-xs">
            <p className="text-slate-500 dark:text-slate-400">{data.confidence_note}</p>
            <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/60">
              {Object.entries(data.live_context).map(([k, v]) => (
                <div key={k} className="truncate">
                  <span className="block text-[10px] capitalize text-slate-500 dark:text-slate-400">
                    {formatContextKey(k)}
                  </span>
                  <span className="font-semibold text-slate-800 dark:text-slate-100">
                    {v === null || v === undefined ? "N/A" : String(v)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </article>
  );
}
