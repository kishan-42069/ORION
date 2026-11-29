// All HTTP calls to the ORION backend live here.
// No fetch() calls elsewhere in the application.

import type {
  HealthResponse,
  TaskRequest,
  TaskSubmitResponse,
  TaskResult,
  TaskTrace,
  DocumentIngestRequest,
  DocumentIngestResponse,
} from './types'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...init?.headers },
    ...init,
  })
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText)
    throw new Error(`${res.status}: ${text}`)
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

export const api = {
  health: (): Promise<HealthResponse> =>
    request<HealthResponse>('/health'),

  submitTask: (body: TaskRequest): Promise<TaskSubmitResponse> =>
    request<TaskSubmitResponse>('/tasks', { method: 'POST', body: JSON.stringify(body) }),

  getTaskResult: (taskId: string): Promise<TaskResult> =>
    request<TaskResult>(`/tasks/${taskId}`),

  getTaskTrace: (taskId: string): Promise<TaskTrace> =>
    request<TaskTrace>(`/tasks/${taskId}/trace`),

  ingestDocument: (body: DocumentIngestRequest): Promise<DocumentIngestResponse> =>
    request<DocumentIngestResponse>('/documents', { method: 'POST', body: JSON.stringify(body) }),

  deleteDocument: (documentId: string): Promise<void> =>
    request<void>(`/documents/${documentId}`, { method: 'DELETE' }),
}
