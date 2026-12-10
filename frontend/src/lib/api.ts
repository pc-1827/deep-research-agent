export type Status = 'queued' | 'running' | 'paused_quota' | 'failed' | 'completed'
export type Depth = 'quick' | 'standard' | 'deep'

export interface Research {
  id: string
  title: string
  description: string
  depth: Depth
  status: Status
  error: string | null
  search_count: number
  created_at: string | null
  started_at: string | null
  completed_at: string | null
  paused_until: string | null
  plan?: { questions: string[] }
  source_count?: number
}

export interface Plan {
  title: string
  description: string
  questions: string[]
}

export interface PlannerView {
  session_id: string
  stage: 'clarify' | 'redirect' | 'review' | 'started' | 'working'
  message?: string
  questions?: string[]
  plan?: Plan
  research_id?: string
}

export interface ReportSource {
  n: number
  url: string
  title: string
  author?: string | null
  published?: string | null
  favicon?: string | null
}

export interface Report {
  markdown: string
  sources: ReportSource[]
  created_at: string
}

export interface ModelUsage {
  model: string
  requests: number
  rpd: number
  rpm: number
  exhausted: boolean
  fast: boolean
  smart: boolean
}

export interface ResearchEvent {
  id: number
  type: string
  payload: Record<string, any>
  created_at: string
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = typeof body?.detail === 'string' ? body.detail : JSON.stringify(body?.detail ?? body)
    throw new ApiError(res.status, detail || res.statusText)
  }
  return body as T
}

const post = <T>(path: string, data: unknown) =>
  request<T>(path, { method: 'POST', body: JSON.stringify(data) })

export const api = {
  listResearch: () => request<Research[]>('/api/research'),
  getResearch: (id: string) => request<Research>(`/api/research/${id}`),
  getReport: (id: string) => request<Report>(`/api/research/${id}/report`),
  resume: (id: string) => post<{ status: string }>(`/api/research/${id}/resume`, {}),
  remove: (id: string) => request<{ deleted: boolean }>(`/api/research/${id}`, { method: 'DELETE' }),
  usage: () => request<ModelUsage[]>('/api/usage'),
  health: () => request<{ ok: boolean; gemini_key: boolean; exa_key: boolean }>('/api/health'),

  startPlanner: (query: string) => post<PlannerView>('/api/planner/sessions', { query }),
  getPlanner: (sid: string) => request<PlannerView>(`/api/planner/sessions/${sid}`),
  answer: (sid: string, answers: string) =>
    post<PlannerView>(`/api/planner/sessions/${sid}/answer`, { answers }),
  revise: (sid: string, feedback: string) =>
    post<PlannerView>(`/api/planner/sessions/${sid}/revise`, { feedback }),
  approve: (sid: string, plan: Plan, depth: Depth) =>
    post<PlannerView>(`/api/planner/sessions/${sid}/approve`, { plan, depth }),
}
