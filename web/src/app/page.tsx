"use client";

import React, { useMemo, useState } from "react";
import dynamic from "next/dynamic";
import useSWR from "swr";
import { AlertCircle, Clock, Info, MapPin, Mountain, Sparkles } from "lucide-react";
import { DataSourcesStrip } from "@/components/DataSourcesStrip";
import { ForecastChart } from "@/components/ForecastChart";
import { HazardCard } from "@/components/HazardCard";
import { SearchBar, type SelectedLocation } from "@/components/SearchBar";
import { apiFetcher, buildPredictUrl } from "@/lib/api";
import type { HazardKey, PredictResponse } from "@/lib/types";

const HazardMap = dynamic(
  () => import("@/components/HazardMap").then((mod) => mod.HazardMap),
  {
    ssr: false,
    loading: () => (
      <div className="h-[420px] animate-pulse rounded-2xl border border-slate-200 bg-slate-100 dark:border-slate-800 dark:bg-slate-900" />
    ),
  }
);

const ORDERED_HAZARDS: HazardKey[] = ["earthquake", "flood", "cyclone", "landslide"];

function DashboardSkeleton() {
  return (
    <div className="space-y-6 animate-pulse">
      <div className="h-20 rounded-2xl bg-slate-200 dark:bg-slate-800" />
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2 xl:grid-cols-4">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="h-72 rounded-2xl bg-slate-200 dark:bg-slate-800" />
        ))}
      </div>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="h-[400px] rounded-2xl bg-slate-200 dark:bg-slate-800" />
        <div className="h-[400px] rounded-2xl bg-slate-200 dark:bg-slate-800" />
      </div>
    </div>
  );
}

export default function HomePage() {
  const [selected, setSelected] = useState<SelectedLocation | null>(null);

  const predictUrl = useMemo(() => {
    if (!selected) return null;
    return buildPredictUrl(selected);
  }, [selected]);

  const { data, error, isLoading, mutate } = useSWR<PredictResponse>(
    predictUrl,
    apiFetcher,
    {
      revalidateOnFocus: false,
      shouldRetryOnError: false,
    }
  );

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6">
      {/* Hero + Search */}
      <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-8">
        <div className="mb-6 max-w-3xl space-y-2">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700 dark:bg-blue-950/70 dark:text-blue-300">
            <Sparkles className="h-3.5 w-3.5" />
            <span>Alertify Multi-Hazard Risk Assessment</span>
          </div>
          <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
            Check multi-hazard risk estimates for any location on Earth
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-300">
            Combines live USGS seismicity, Open-Meteo weather &amp; GloFAS river discharge,
            terrain slope, marine sea-surface temperature, and GDACS disaster alerts with
            calibrated LightGBM models and SHAP explanations.
          </p>
        </div>

        <SearchBar onSelect={setSelected} isLoading={isLoading} />
      </section>

      {/* Empty State */}
      {!selected && !isLoading && (
        <section className="rounded-2xl border border-dashed border-slate-300 bg-white/70 p-10 text-center dark:border-slate-700 dark:bg-slate-900/50">
          <MapPin className="mx-auto h-10 w-10 text-blue-500" />
          <h2 className="mt-3 text-lg font-bold text-slate-900 dark:text-white">
            Select a location to generate a risk estimate
          </h2>
          <p className="mx-auto mt-1 max-w-xl text-sm text-slate-600 dark:text-slate-400">
            Search any city above, click <strong>Use my location</strong>, or pick one of the
            example cities (<strong>Ranchi</strong>, <strong>Tokyo</strong>,{" "}
            <strong>Kathmandu</strong>, <strong>Miami</strong>) to inspect all four hazard models.
          </p>
        </section>
      )}

      {/* Loading Skeleton */}
      {isLoading && <DashboardSkeleton />}

      {/* Friendly Error State */}
      {error && !isLoading && (
        <section className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-rose-900 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-start gap-3">
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600 dark:text-rose-400" />
              <div>
                <h2 className="text-sm font-bold">Could not load hazard risk estimate</h2>
                <p className="mt-0.5 text-xs">{error.message}</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => mutate()}
              className="self-start rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-700"
            >
              Retry
            </button>
          </div>
        </section>
      )}

      {/* Results Dashboard */}
      {data && !isLoading && (
        <div className="space-y-6">
          {/* Demo Model Notice if flagged */}
          {data.model_info.demo_mode && (
            <div className="flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
              <Info className="h-4 w-4 shrink-0" />
              <span>
                <strong>Demo Model Mode:</strong> One or more models were trained on bundled sample
                fallback data. See About the Model for details.
              </span>
            </div>
          )}

          {/* Location Summary Header */}
          <section className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200 bg-white px-5 py-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-50 text-blue-600 dark:bg-blue-950/60 dark:text-blue-400">
                <MapPin className="h-5 w-5" />
              </div>
              <div>
                <h2 className="text-lg font-bold text-slate-900 dark:text-white">
                  {data.location.name}, {data.location.country}
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Lat {data.location.lat.toFixed(4)}, Lon {data.location.lon.toFixed(4)}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 dark:text-slate-300">
              <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-100 px-3 py-1.5 font-medium dark:bg-slate-800">
                <Mountain className="h-3.5 w-3.5 text-slate-500" />
                Elevation: {data.location.elevation} m
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-100 px-3 py-1.5 font-medium dark:bg-slate-800">
                <Clock className="h-3.5 w-3.5 text-slate-500" />
                Updated: {new Date(data.generated_at).toLocaleTimeString()}
              </span>
            </div>
          </section>

          {/* 4 Hazard Cards */}
          <section className="grid grid-cols-1 gap-5 md:grid-cols-2 xl:grid-cols-4">
            {ORDERED_HAZARDS.map((key) => (
              <HazardCard key={key} hazardKey={key} data={data.hazards[key]} />
            ))}
          </section>

          {/* Map + 7-Day Timeline */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <HazardMap
              location={data.location}
              recentEarthquakes={data.recent_earthquakes}
              activeAlerts={data.active_alerts}
            />
            <ForecastChart data={data.forecast_timeline} />
          </section>

          {/* Data Sources Status Strip */}
          <DataSourcesStrip statuses={data.data_sources_status} />
        </div>
      )}
    </div>
  );
}
