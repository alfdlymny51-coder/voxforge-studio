import type {
  AbuseAlert,
  ArchitectureSpec,
  AuditLog,
  Project,
  SynthesisResult,
  TrainingJob,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "";

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export function wsUrl(path: string): string {
  if (API_BASE) {
    return API_BASE.replace(/^http/, "ws") + path;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${path}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || JSON.stringify(data);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; gpu_available: boolean; gpu_name: string | null; encryption: string }>("/api/health"),
  architectures: () => request<{ architectures: Record<string, ArchitectureSpec> }>("/api/architecture"),
  listProjects: () => request<Project[]>("/api/projects"),
  getProject: (id: string) => request<Project>(`/api/projects/${id}`),
  createProject: (body: { name: string; speaker_name: string; language: string; description: string }) =>
    request<Project>("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteProject: (id: string) => request<{ status: string }>(`/api/projects/${id}`, { method: "DELETE" }),
  submitConsent: (projectId: string, formData: FormData) =>
    request<{ consent_verified: boolean; proof_sha256: string }>(`/api/projects/${projectId}/consent`, {
      method: "POST",
      body: formData,
    }),
  uploadSample: (projectId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request(`/api/projects/${projectId}/samples`, { method: "POST", body: fd });
  },
  startTraining: (projectId: string, body: { architecture: string; epochs: number; learning_rate: number }) =>
    request<{ job_id: string }>(`/api/projects/${projectId}/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  getJob: (jobId: string) => request<TrainingJob>(`/api/jobs/${jobId}`),
  importModel: (projectId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<{ engine: string; status: string; language: string }>(
      `/api/projects/${projectId}/model/import`,
      { method: "POST", body: fd }
    );
  },
  synthesize: (
    projectId: string,
    body: { text: string; speed: number; pitch_shift: number; temperature: number; quality: string }
  ) =>
    request<SynthesisResult>(`/api/projects/${projectId}/synthesize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  auditLogs: () => request<AuditLog[]>("/api/audit"),
  abuseAlerts: () => request<AbuseAlert[]>("/api/alerts"),
};
