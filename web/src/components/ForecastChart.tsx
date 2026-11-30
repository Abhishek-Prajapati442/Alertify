"use client";

import React from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ForecastTimelinePoint } from "@/lib/types";

export function ForecastChart({ data }: { data: ForecastTimelinePoint[] }) {
  if (!data || data.length === 0) {
    return (
      <div className="flex h-[360px] items-center justify-center rounded-2xl border border-slate-200 bg-white p-5 text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        7-day weather forecast timeline unavailable (upstream forecast source degraded).
      </div>
    );
  }

  const formatted = data.map((d) => ({
    ...d,
    shortDate: d.date.slice(5),
  }));

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-4">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white">
          7-Day Flood &amp; Landslide Risk Trajectory
        </h3>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Daily estimated risk (%) alongside Open-Meteo forecast precipitation (mm)
        </p>
      </div>

      <div className="h-[310px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={formatted} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.25} />
            <XAxis dataKey="shortDate" tick={{ fontSize: 11 }} />
            <YAxis
              yAxisId="left"
              domain={[0, 100]}
              tick={{ fontSize: 11 }}
              unit="%"
            />
            <YAxis
              yAxisId="right"
              orientation="right"
              tick={{ fontSize: 11 }}
              unit="mm"
            />
            <Tooltip
              contentStyle={{
                borderRadius: "12px",
                borderColor: "#cbd5e1",
                fontSize: "12px",
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px" }} />
            <Bar
              yAxisId="right"
              dataKey="forecast_rain_mm"
              name="Forecast Rain (mm)"
              fill="#38bdf8"
              fillOpacity={0.35}
              radius={[4, 4, 0, 0]}
            />
            <Line
              yAxisId="left"
              type="monotone"
              dataKey="flood_risk_percent"
              name="Flood Risk (%)"
              stroke="#2563eb"
              strokeWidth={2.5}
              dot={{ r: 3 }}
            />
            <Line
              yAxisId="left"
              type="monotone"
              dataKey="landslide_risk_percent"
              name="Landslide Risk (%)"
              stroke="#d97706"
              strokeWidth={2.5}
              dot={{ r: 3 }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
