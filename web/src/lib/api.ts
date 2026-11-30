import type { GeocodeResponse, ModelInfoResponse, PredictResponse } from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") ||
  "http://localhost:8000";

export const DISCLAIMER_TEXT =
  "Educational risk estimate. Not an official warning. Follow USGS, IMD, NDMA and local authorities.";

export async function apiFetcher<T>(url: string): Promise<T> {
  const res = await fetch(url, {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function buildGeocodeUrl(query: string): string {
  const params = new URLSearchParams({ q: query, limit: "6" });
  return `${API_BASE_URL}/geocode?${params.toString()}`;
}

export function buildPredictUrl(args: {
  place?: string;
  lat?: number;
  lon?: number;
  name?: string;
  country?: string;
}): string {
  const params = new URLSearchParams();
  if (args.lat !== undefined && args.lon !== undefined) {
    params.set("lat", String(args.lat));
    params.set("lon", String(args.lon));
    if (args.name) params.set("name", args.name);
    if (args.country) params.set("country", args.country);
  } else if (args.place) {
    params.set("place", args.place);
  }
  return `${API_BASE_URL}/predict?${params.toString()}`;
}

export const MODEL_INFO_URL = `${API_BASE_URL}/model-info`;

export type { GeocodeResponse, ModelInfoResponse, PredictResponse };
