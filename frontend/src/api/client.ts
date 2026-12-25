import type {
  DetectResponse,
  HealthResponse,
  IdentifyResponse,
  PlayerDossier,
  PlayerListResponse,
  PlayerNewsResponse,
  SampleQuickPick,
  TickerItem,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) {
        msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export function mediaUrl(path: string | null | undefined): string {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export async function detectByFile(file: File): Promise<DetectResponse> {
  const fd = new FormData();
  fd.append("file", file);
  return requestJson<DetectResponse>("/api/detect", { method: "POST", body: fd });
}

export async function detectByUrl(url: string): Promise<DetectResponse> {
  return requestJson<DetectResponse>("/api/detect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
}

export async function identifyByFile(file: File): Promise<IdentifyResponse> {
  const fd = new FormData();
  fd.append("file", file);
  return requestJson<IdentifyResponse>("/api/identify", { method: "POST", body: fd });
}

export async function identifyByUrl(url: string): Promise<IdentifyResponse> {
  return requestJson<IdentifyResponse>("/api/identify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
}

export async function fetchSamples(): Promise<SampleQuickPick[]> {
  const data = await requestJson<{ samples: SampleQuickPick[] }>("/api/samples");
  return data.samples;
}

export async function fetchPlayers(params: {
  search?: string;
  role?: string;
  era?: string;
  team?: string;
  sort?: string;
  page?: number;
  page_size?: number;
}): Promise<PlayerListResponse> {
  const q = new URLSearchParams();
  if (params.search) q.set("search", params.search);
  if (params.role && params.role !== "All") q.set("role", params.role);
  if (params.era && params.era !== "All") q.set("era", params.era);
  if (params.team && params.team !== "All") q.set("team", params.team);
  if (params.sort) q.set("sort", params.sort);
  if (params.page) q.set("page", String(params.page));
  if (params.page_size) q.set("page_size", String(params.page_size));
  return requestJson<PlayerListResponse>(`/api/players?${q.toString()}`);
}

export async function fetchPlayerDossier(slug: string): Promise<PlayerDossier> {
  return requestJson<PlayerDossier>(`/api/players/${encodeURIComponent(slug)}`);
}

export async function fetchPlayerNews(slug: string): Promise<PlayerNewsResponse> {
  return requestJson<PlayerNewsResponse>(`/api/players/${encodeURIComponent(slug)}/news`);
}

export async function fetchTicker(): Promise<TickerItem[]> {
  const data = await requestJson<{ items: TickerItem[] }>("/api/ticker");
  return data.items;
}

export async function fetchDatasetSummary(): Promise<any> {
  return requestJson<any>("/api/dataset/summary");
}

export async function fetchModelInfo(): Promise<any> {
  return requestJson<any>("/api/model/info");
}

export async function fetchEvaluationSummary(): Promise<any> {
  return requestJson<any>("/api/evaluation/summary");
}

export async function enrollPlayerAdmin(params: {
  token: string;
  name: string;
  slug?: string;
  role: string;
  era: string;
  confirmIndian: boolean;
  files: File[];
}): Promise<any> {
  const fd = new FormData();
  fd.append("name", params.name);
  if (params.slug) fd.append("slug", params.slug);
  fd.append("role", params.role);
  fd.append("era", params.era);
  fd.append("confirm_indian_cricketer", String(params.confirmIndian));
  for (const f of params.files) {
    fd.append("files", f);
  }
  return requestJson<any>("/api/admin/enroll", {
    method: "POST",
    headers: { "X-Admin-Token": params.token },
    body: fd,
  });
}
