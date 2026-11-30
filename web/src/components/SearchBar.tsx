"use client";

import React, { useEffect, useRef, useState } from "react";
import useSWR from "swr";
import { Compass, Loader2, MapPin, Search } from "lucide-react";
import { apiFetcher, buildGeocodeUrl } from "@/lib/api";
import type { GeocodeCandidate, GeocodeResponse } from "@/lib/types";

export interface SelectedLocation {
  place?: string;
  lat?: number;
  lon?: number;
  name?: string;
  country?: string;
}

const EXAMPLE_CITIES = [
  { name: "Ranchi", country: "India", lat: 23.3441, lon: 85.3096 },
  { name: "Tokyo", country: "Japan", lat: 35.6895, lon: 139.6917 },
  { name: "Kathmandu", country: "Nepal", lat: 27.7017, lon: 85.3206 },
  { name: "Miami", country: "United States", lat: 25.7743, lon: -80.1937 },
];

interface SearchBarProps {
  onSelect: (loc: SelectedLocation) => void;
  isLoading: boolean;
}

export function SearchBar({ onSelect, isLoading }: SearchBarProps) {
  const [input, setInput] = useState("");
  const [debounced, setDebounced] = useState("");
  const [open, setOpen] = useState(false);
  const [geoBusy, setGeoBusy] = useState(false);
  const [geoErr, setGeoErr] = useState<string | null>(null);
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const t = setTimeout(() => setDebounced(input.trim()), 280);
    return () => clearTimeout(t);
  }, [input]);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const { data: geoData, isLoading: searching } = useSWR<GeocodeResponse>(
    debounced.length >= 2 ? buildGeocodeUrl(debounced) : null,
    apiFetcher,
    { revalidateOnFocus: false }
  );

  const handleChooseCandidate = (c: GeocodeCandidate) => {
    setInput(`${c.name}, ${c.country}`);
    setOpen(false);
    setGeoErr(null);
    onSelect({ lat: c.lat, lon: c.lon, name: c.name, country: c.country });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = input.trim();
    if (!q) return;
    setOpen(false);
    setGeoErr(null);
    if (geoData?.results?.length) {
      handleChooseCandidate(geoData.results[0]);
    } else {
      onSelect({ place: q });
    }
  };

  const handleUseMyLocation = () => {
    if (!navigator.geolocation) {
      setGeoErr("Geolocation is not supported by your browser.");
      return;
    }
    setGeoBusy(true);
    setGeoErr(null);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setGeoBusy(false);
        const lat = Number(pos.coords.latitude.toFixed(4));
        const lon = Number(pos.coords.longitude.toFixed(4));
        setInput(`My Location (${lat}, ${lon})`);
        onSelect({ lat, lon, name: "My Current Location", country: "GPS Coordinates" });
      },
      (err) => {
        setGeoBusy(false);
        setGeoErr(err.message || "Unable to retrieve your location.");
      },
      { timeout: 10000 }
    );
  };

  return (
    <div className="space-y-3" ref={boxRef}>
      <form onSubmit={handleSubmit} className="relative flex flex-col gap-2 sm:flex-row">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              setOpen(true);
            }}
            onFocus={() => setOpen(true)}
            placeholder="Search any city or place (e.g., Ranchi, Tokyo, Kathmandu, Miami)..."
            aria-label="Search location"
            className="w-full rounded-xl border border-slate-300 bg-white py-3 pl-10 pr-10 text-sm text-slate-900 shadow-sm outline-none transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
          />
          {(searching || isLoading) && (
            <Loader2 className="absolute right-3.5 top-1/2 h-4 w-4 -translate-y-1/2 animate-spin text-blue-500" />
          )}

          {open && debounced.length >= 2 && geoData?.results && geoData.results.length > 0 && (
            <ul className="absolute left-0 right-0 top-full z-40 mt-1.5 max-h-64 overflow-y-auto rounded-xl border border-slate-200 bg-white py-1 shadow-lg dark:border-slate-700 dark:bg-slate-900">
              {geoData.results.map((c, idx) => (
                <li key={`${c.name}-${c.lat}-${c.lon}-${idx}`}>
                  <button
                    type="button"
                    onClick={() => handleChooseCandidate(c)}
                    className="flex w-full items-center justify-between px-4 py-2.5 text-left text-sm transition hover:bg-slate-100 dark:hover:bg-slate-800"
                  >
                    <span className="flex items-center gap-2 font-medium text-slate-800 dark:text-slate-100">
                      <MapPin className="h-4 w-4 shrink-0 text-blue-500" />
                      <span>
                        {c.name}
                        {c.admin1 ? `, ${c.admin1}` : ""}
                      </span>
                    </span>
                    <span className="text-xs text-slate-500 dark:text-slate-400">
                      {c.country} ({c.lat.toFixed(2)}, {c.lon.toFixed(2)})
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="flex gap-2">
          <button
            type="submit"
            disabled={!input.trim() || isLoading}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Assess Risk
          </button>

          <button
            type="button"
            onClick={handleUseMyLocation}
            disabled={geoBusy || isLoading}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {geoBusy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Compass className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
            )}
            <span>Use my location</span>
          </button>
        </div>
      </form>

      {geoErr && (
        <p className="text-xs text-rose-600 dark:text-rose-400">{geoErr}</p>
      )}

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="text-slate-500 dark:text-slate-400">Try examples:</span>
        {EXAMPLE_CITIES.map((city) => (
          <button
            key={city.name}
            type="button"
            onClick={() => {
              setInput(`${city.name}, ${city.country}`);
              setOpen(false);
              onSelect({
                lat: city.lat,
                lon: city.lon,
                name: city.name,
                country: city.country,
              });
            }}
            className="rounded-full border border-slate-200 bg-white px-3 py-1 font-medium text-slate-700 transition hover:border-blue-400 hover:text-blue-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-blue-500 dark:hover:text-blue-400"
          >
            {city.name}
          </button>
        ))}
      </div>
    </div>
  );
}
