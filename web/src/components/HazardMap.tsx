"use client";

import React, { useEffect, useMemo } from "react";
import {
  Circle,
  CircleMarker,
  MapContainer,
  Marker,
  Popup,
  TileLayer,
  useMap,
} from "react-leaflet";
import L from "leaflet";
import type { ActiveAlert, NearbyEarthquake } from "@/lib/types";

function RecenterMap({ lat, lon }: { lat: number; lon: number }) {
  const map = useMap();
  useEffect(() => {
    map.setView([lat, lon], 7, { animate: true });
  }, [lat, lon, map]);
  return null;
}

interface HazardMapProps {
  location: {
    name: string;
    country: string;
    lat: number;
    lon: number;
    elevation: number;
  };
  recentEarthquakes: NearbyEarthquake[];
  activeAlerts: ActiveAlert[];
}

export function HazardMap({
  location,
  recentEarthquakes,
  activeAlerts,
}: HazardMapProps) {
  const centerIcon = useMemo(
    () =>
      L.divIcon({
        className: "alertify-center-pin",
        html: `<div style="width:18px;height:18px;border-radius:9999px;background:#2563eb;border:3px solid #ffffff;box-shadow:0 2px 8px rgba(0,0,0,0.4);"></div>`,
        iconSize: [18, 18],
        iconAnchor: [9, 9],
      }),
    []
  );

  const alertIcon = useMemo(
    () =>
      L.divIcon({
        className: "alertify-gdacs-pin",
        html: `<div style="width:20px;height:20px;border-radius:6px;background:#dc2626;border:2px solid #ffffff;color:#fff;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 8px rgba(0,0,0,0.4);">!</div>`,
        iconSize: [20, 20],
        iconAnchor: [10, 10],
      }),
    []
  );

  const alertsWithCoords = activeAlerts.filter(
    (a) => typeof a.lat === "number" && typeof a.lon === "number"
  );

  return (
    <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-3.5 dark:border-slate-800">
        <div>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            Regional Hazard Map (100 km Radius)
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            OpenStreetMap base layer with recent USGS earthquakes (90d) &amp; GDACS alerts
          </p>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-slate-600 dark:text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-blue-600" /> Target
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-orange-500" /> USGS Quake
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded bg-red-600" /> GDACS Alert
          </span>
        </div>
      </div>

      <div className="h-[360px] w-full">
        <MapContainer
          center={[location.lat, location.lon]}
          zoom={7}
          scrollWheelZoom={false}
          className="h-full w-full"
        >
          <RecenterMap lat={location.lat} lon={location.lon} />
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          <Circle
            center={[location.lat, location.lon]}
            radius={100000}
            pathOptions={{
              color: "#2563eb",
              fillColor: "#3b82f6",
              fillOpacity: 0.08,
              weight: 1.5,
              dashArray: "5 5",
            }}
          />

          <Marker position={[location.lat, location.lon]} icon={centerIcon}>
            <Popup>
              <div className="text-xs">
                <p className="font-bold">{location.name}</p>
                <p>{location.country}</p>
                <p>Elevation: {location.elevation} m</p>
              </div>
            </Popup>
          </Marker>

          {recentEarthquakes.map((eq) => {
            const r = Math.max(5, Math.min(18, (eq.mag - 1.5) * 3.2));
            const color = eq.mag >= 5.0 ? "#dc2626" : eq.mag >= 4.0 ? "#f97316" : "#f59e0b";
            return (
              <CircleMarker
                key={eq.id}
                center={[eq.lat, eq.lon]}
                radius={r}
                pathOptions={{
                  color,
                  fillColor: color,
                  fillOpacity: 0.55,
                  weight: 1.5,
                }}
              >
                <Popup>
                  <div className="text-xs">
                    <p className="font-bold">M{eq.mag.toFixed(1)} Earthquake</p>
                    <p>{eq.place}</p>
                    <p>Depth: {eq.depth_km} km | Dist: {eq.distance_km} km</p>
                    <p className="text-[10px] text-slate-500">
                      {new Date(eq.time_iso).toLocaleDateString()}
                    </p>
                  </div>
                </Popup>
              </CircleMarker>
            );
          })}

          {alertsWithCoords.map((al) => (
            <Marker
              key={`${al.event_id}-${al.hazard_type}`}
              position={[al.lat as number, al.lon as number]}
              icon={alertIcon}
            >
              <Popup>
                <div className="text-xs space-y-1">
                  <p className="font-bold text-red-700">
                    {al.hazard_type} ({al.alert_level})
                  </p>
                  <p>{al.title}</p>
                  {al.distance_km !== null && al.distance_km !== undefined && (
                    <p>Distance: {al.distance_km.toFixed(0)} km</p>
                  )}
                  {al.url && (
                    <a
                      href={al.url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-blue-600 underline"
                    >
                      GDACS Report
                    </a>
                  )}
                </div>
              </Popup>
            </Marker>
          ))}
        </MapContainer>
      </div>
    </div>
  );
}
