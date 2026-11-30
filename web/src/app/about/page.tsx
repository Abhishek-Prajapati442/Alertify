"use client";

import React from "react";
import useSWR from "swr";
import { AlertTriangle, Database, ExternalLink, Layers, ShieldCheck } from "lucide-react";
import { apiFetcher, MODEL_INFO_URL } from "@/lib/api";
import type { ModelInfoResponse } from "@/lib/types";

const HAZARD_DESCRIPTIONS: Record<
  string,
  { title: string; target: string; features: string; limitations: string }
> = {
  earthquake: {
    title: "Earthquake (Probabilistic Seismic Risk)",
    target: "Probability of at least one M5.0+ earthquake within 100 km over the next 30 days.",
    features:
      "1°×1° cell & neighbor earthquake counts (30/90/365 days), max magnitude, mean focal depth, log10 seismic energy, Gutenberg-Richter b-value estimate, days since last M5+.",
    limitations:
      "Earthquakes CANNOT be predicted. This score estimates short-term background and aftershock clustering probability from historical catalogs, never an exact event forecast.",
  },
  flood: {
    title: "Flood (7-Day Hydrological Risk)",
    target: "Likelihood of flood exceedance within the next 7 days.",
    features:
      "Antecedent precipitation (1/3/7/30 days), 3-day & 7-day forecast rainfall, volumetric soil moisture (0–7 cm), GloFAS river discharge, historical discharge percentile, and elevation.",
    limitations:
      "Where global pixel-level flood databases are unavailable, training labels combine GDACS alerts with documented GloFAS extreme discharge (>=95th percentile) and heavy rainfall proxy labels. Urban drainage and dam releases are not modeled.",
  },
  cyclone: {
    title: "Cyclone (7-Day Tropical Track Risk)",
    target: "Probability of a tropical cyclone track within ~300 km in the next 7 days.",
    features:
      "Sea surface temperature (SST), seasonal month encoding, ocean basin, distance to coastline, 10m wind speed, mean sea-level pressure, distance to nearest active GDACS storm, and latitude.",
    limitations:
      "Points farther than ~500 km inland are capped at Very Low tropical cyclone risk because cyclonic wind fields weaken rapidly over land, though remnant inland rain can still elevate flood risk.",
  },
  landslide: {
    title: "Landslide (7-Day Terrain & Rainfall Risk)",
    target: "Likelihood of a rainfall-triggered landslide within ~10 km over the next 7 days.",
    features:
      "Terrain slope computed from 4-neighbor elevations, elevation, antecedent rainfall (3/7/14/30 days), soil moisture, and 3/7-day forecast rainfall.",
    limitations:
      "Local lithology, deforestation, road-cutting, and micro-scale soil cohesion are not directly observed at ~1 km elevation grid resolution.",
  },
};

const DATA_SOURCES = [
  {
    name: "Open-Meteo Geocoding, Forecast, Archive, Elevation, Flood & Marine APIs",
    url: "https://open-meteo.com/",
    desc: "Keyless global weather, historical precipitation, GloFAS river discharge, elevation, and sea-surface temperature.",
  },
  {
    name: "USGS FDSN Earthquake Hazards Program",
    url: "https://earthquake.usgs.gov/fdsnws/event/1/",
    desc: "Real-time and historical global earthquake catalog.",
  },
  {
    name: "NOAA IBTrACS (International Best Track Archive)",
    url: "https://www.ncei.noaa.gov/products/international-best-track-archive",
    desc: "Historical global tropical cyclone best-track records.",
  },
  {
    name: "NASA Global Landslide Catalog (COOLR)",
    url: "https://landslides.nasa.gov/",
    desc: "Global inventory of rainfall-triggered landslide events.",
  },
  {
    name: "GDACS (Global Disaster Alert and Coordination System)",
    url: "https://www.gdacs.org/",
    desc: "Near real-time global tropical cyclone, flood, and earthquake alerts.",
  },
];

export default function AboutModelPage() {
  const { data, error, isLoading } = useSWR<ModelInfoResponse>(MODEL_INFO_URL, apiFetcher);

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-8 sm:px-6">
      <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-8">
        <h1 className="text-2xl font-extrabold text-slate-900 dark:text-white sm:text-3xl">
          About the Alertify / HazardWatch AI Models
        </h1>
        <p className="mt-2 max-w-3xl text-sm text-slate-600 dark:text-slate-300">
          Transparent documentation of model architecture, strict time-based validation metrics,
          probability calibration, feature definitions, and scientific limitations.
        </p>

        {data?.demo_mode && (
          <div className="mt-4 flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>
              <strong>Demo Model Flag Active:</strong> At least one model was trained on bundled
              sample data because an upstream archive mirror was unreachable.
            </span>
          </div>
        )}

        {data && (
          <div className="mt-5 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
            <div className="rounded-xl bg-slate-50 p-3.5 dark:bg-slate-800/70">
              <span className="text-slate-500 dark:text-slate-400">Model Version</span>
              <p className="mt-1 font-bold text-slate-900 dark:text-white">{data.version}</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-3.5 dark:bg-slate-800/70">
              <span className="text-slate-500 dark:text-slate-400">Split Strategy</span>
              <p className="mt-1 font-bold text-slate-900 dark:text-white">
                {data.split_strategy || "Chronological time-based split"}
              </p>
            </div>
            <div className="rounded-xl bg-slate-50 p-3.5 dark:bg-slate-800/70">
              <span className="text-slate-500 dark:text-slate-400">Training Data</span>
              <p className="mt-1 font-bold text-slate-900 dark:text-white">{data.trained_on}</p>
            </div>
          </div>
        )}
      </section>

      {/* Honest Metrics Table */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex items-center gap-2">
          <ShieldCheck className="h-5 w-5 text-blue-600 dark:text-blue-400" />
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            Held-Out Test Metrics (Chronological Split)
          </h2>
        </div>

        {isLoading && <div className="h-36 animate-pulse rounded-xl bg-slate-100 dark:bg-slate-800" />}
        {error && (
          <p className="text-sm text-rose-600 dark:text-rose-400">
            Could not load /model-info from API: {error.message}
          </p>
        )}

        {data?.hazards && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-2.5 pr-4 font-semibold">Hazard</th>
                  <th className="py-2.5 pr-4 font-semibold">ROC-AUC</th>
                  <th className="py-2.5 pr-4 font-semibold">PR-AUC</th>
                  <th className="py-2.5 pr-4 font-semibold">Precision (@0.5)</th>
                  <th className="py-2.5 pr-4 font-semibold">Recall (@0.5)</th>
                  <th className="py-2.5 pr-4 font-semibold">Brier Score</th>
                  <th className="py-2.5 pr-4 font-semibold">Calibration</th>
                  <th className="py-2.5 pr-4 font-semibold">Test Rows</th>
                  <th className="py-2.5 font-semibold">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {Object.entries(data.hazards).map(([hz, m]) => {
                  const prec = m.precision ?? m.precision_at_0_5 ?? 0;
                  const rec = m.recall ?? m.recall_at_0_5 ?? 0;
                  return (
                    <tr key={hz} className="text-slate-700 dark:text-slate-200">
                      <td className="py-3 pr-4 font-bold capitalize">{hz}</td>
                      <td className="py-3 pr-4 font-mono">{m.roc_auc.toFixed(4)}</td>
                      <td className="py-3 pr-4 font-mono">{m.pr_auc.toFixed(4)}</td>
                      <td className="py-3 pr-4 font-mono">{prec.toFixed(4)}</td>
                      <td className="py-3 pr-4 font-mono">{rec.toFixed(4)}</td>
                      <td className="py-3 pr-4 font-mono">{m.brier_score.toFixed(4)}</td>
                      <td className="py-3 pr-4 capitalize">{m.calibration}</td>
                      <td className="py-3 pr-4 font-mono">{m.split_counts?.test ?? "-"}</td>
                      <td className="py-3 text-[11px] text-slate-500 dark:text-slate-400">
                        {m.data_source || (m.is_demo_model ? "demo_sample" : "open_dataset")}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Modeling Approach & Limitations */}
      <section className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {Object.entries(HAZARD_DESCRIPTIONS).map(([key, info]) => (
          <article
            key={key}
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
          >
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-blue-600 dark:text-blue-400" />
              <h3 className="text-base font-bold text-slate-900 dark:text-white">{info.title}</h3>
            </div>
            <dl className="mt-3 space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <div>
                <dt className="font-semibold text-slate-800 dark:text-slate-100">Target</dt>
                <dd>{info.target}</dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-800 dark:text-slate-100">
                  Shared Features
                </dt>
                <dd>{info.features}</dd>
              </div>
              <div>
                <dt className="font-semibold text-amber-700 dark:text-amber-400">Limitations</dt>
                <dd>{info.limitations}</dd>
              </div>
            </dl>
          </article>
        ))}
      </section>

      {/* Data Sources */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex items-center gap-2">
          <Database className="h-5 w-5 text-cyan-600 dark:text-cyan-400" />
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            Open Geophysical Data Sources
          </h2>
        </div>
        <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {DATA_SOURCES.map((src) => (
            <li
              key={src.name}
              className="rounded-xl border border-slate-100 bg-slate-50 p-3.5 dark:border-slate-800 dark:bg-slate-800/50"
            >
              <a
                href={src.url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-xs font-bold text-blue-600 hover:underline dark:text-blue-400"
              >
                <span>{src.name}</span>
                <ExternalLink className="h-3 w-3" />
              </a>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">{src.desc}</p>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
