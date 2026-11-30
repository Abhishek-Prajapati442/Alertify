import { CheckCircle2, AlertCircle, XCircle } from "lucide-react";
import type { SourceStatus } from "@/lib/types";

const SOURCE_LABELS: Record<string, string> = {
  usgs_earthquakes: "USGS Earthquakes",
  open_meteo_weather: "Open-Meteo Weather",
  open_meteo_flood: "Open-Meteo GloFAS Flood",
  open_meteo_elevation: "Open-Meteo Elevation",
  open_meteo_marine: "Open-Meteo Marine SST",
  gdacs_alerts: "GDACS Disaster Alerts",
};

export function DataSourcesStrip({
  statuses,
}: {
  statuses: Record<string, SourceStatus>;
}) {
  return (
    <section className="rounded-2xl border border-slate-200 bg-white px-5 py-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          Live Upstream Data Sources
        </span>
        <div className="flex flex-wrap gap-2">
          {Object.entries(statuses).map(([key, st]) => {
            const label = SOURCE_LABELS[key] || key;
            if (st === "ok") {
              return (
                <span
                  key={key}
                  className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {label}: OK
                </span>
              );
            }
            if (st === "degraded") {
              return (
                <span
                  key={key}
                  className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800 dark:bg-amber-950/60 dark:text-amber-300"
                >
                  <AlertCircle className="h-3.5 w-3.5" />
                  {label}: Degraded
                </span>
              );
            }
            return (
              <span
                key={key}
                className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-1 text-xs font-medium text-rose-700 dark:bg-rose-950/60 dark:text-rose-300"
              >
                <XCircle className="h-3.5 w-3.5" />
                {label}: Unavailable
              </span>
            );
          })}
        </div>
      </div>
    </section>
  );
}
