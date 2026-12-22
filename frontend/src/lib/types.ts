// Backend API schemas and frontend domain types.
// All fields mirror the Pydantic models in src/adaptive_compiler/api/routes.py.

export interface HealthResponse {
  status: string
  version: string
  model: string
}

export interface TaskRequest {
  query: string
  constraints?: Record<string, unknown>
  budget?: {
    max_tokens?: number
    max_llm_calls?: number
    max_retrieval_rounds?: number
    timeout_seconds?: number
  }
}

export interface TaskSubmitResponse {
  task_id: string
  status: string
  profile: Record<string, unknown>
  dag_node_count: number
}

export interface Citation {
  doc_index: number
  page: number | null
  chunk_id: string
}

export interface TaskResult {
  task_id: string
  status: string
  final_answer: string
  citations: Citation[]
  uncertainty_level: string
  uncertainty_reasons: string[]
  injection_warnings: string[]
}

export interface NodeTrace {
  node_id: string
  node_type: string
  status: string
  prompt_tokens: number
  completion_tokens: number
  duration_seconds: number
  error: string | null
  details?: Record<string, unknown>
}

export interface TaskTrace {
  task_id: string
  total_tokens: number
  total_llm_calls: number
  total_duration_seconds: number
  replan_count: number
  success: boolean
  nodes: NodeTrace[]
}

export interface DocumentIngestRequest {
  title: string
  content: string
  format: 'markdown' | 'txt' | 'pdf'
}

export interface DocumentIngestResponse {
  document_id: string
  chunk_count: number
  status: string
}

// Frontend-only types

export type MessageStatus = 'pending' | 'completed' | 'failed'

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  status: MessageStatus
  taskId?: string
  taskResult?: TaskResult
  trace?: TaskTrace
  timestamp: Date
}

export interface Conversation {
  id: string
  title: string
  messages: Message[]
  createdAt: Date
}

export type View = 'home' | 'chat' | 'documents'
