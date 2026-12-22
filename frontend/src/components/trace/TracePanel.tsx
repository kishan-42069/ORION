import { useState } from 'react'
import { ChevronRight, Clock, Cpu, AlertCircle, CheckCircle } from 'lucide-react'
import { cn, formatDuration } from '../../lib/utils'
import type { TaskTrace, NodeTrace } from '../../lib/types'

export function TracePanel({ trace }: { trace: TaskTrace }) {
  const [expanded, setExpanded] = useState(false)

  return (
    <div className="mt-4 border border-line rounded-lg overflow-hidden text-xs">
      {/* Summary */}
      <button
        onClick={() => setExpanded(v => !v)}
        className="flex items-center w-full px-4 py-2.5 text-tx-secondary hover:text-tx-primary hover:bg-bg-card/40 transition-colors gap-2"
      >
        <ChevronRight
          className={cn('w-3.5 h-3.5 transition-transform duration-150 shrink-0', expanded && 'rotate-90')}
        />
        <span className="font-medium">Execution trace</span>
        <span className="text-line mx-0.5">&middot;</span>
        <span>{trace.nodes.length} nodes</span>
        <span className="text-line mx-0.5">&middot;</span>
        <span>{formatDuration(trace.total_duration_seconds)}</span>
        <span className="text-line mx-0.5">&middot;</span>
        <span>{trace.total_tokens.toLocaleString()} tokens</span>
        <div className="ml-auto">
          {trace.success
            ? <CheckCircle className="w-3.5 h-3.5 text-accent" />
            : <AlertCircle className="w-3.5 h-3.5 text-red-400" />
          }
        </div>
      </button>

      {/* Node rows */}
      {expanded && (
        <div className="border-t border-line divide-y divide-line">
          {trace.nodes.map(node => (
            <NodeRow key={node.node_id} node={node} />
          ))}
        </div>
      )}
    </div>
  )
}

interface RetrievedChunkMeta {
  chunk_id?: string
  section?: string
  score?: number
}

function NodeRow({ node }: { node: NodeTrace }) {
  const ok  = node.status === 'success' || node.status === 'completed'
  const err = node.status === 'failed'  || node.status === 'error'
  const tokens = node.prompt_tokens + node.completion_tokens
  const rawChunks = node.details?.chunks
  const chunks = Array.isArray(rawChunks) ? (rawChunks as RetrievedChunkMeta[]) : []

  return (
    <div className="px-4 py-2.5 bg-bg-main text-xs">
      <div className="flex items-center gap-3">
        <div className={cn(
          'w-1.5 h-1.5 rounded-full shrink-0',
          ok  ? 'bg-accent'      :
          err ? 'bg-red-400'     :
                'bg-tx-secondary/40',
        )} />
        <span className="font-mono bg-bg-card text-tx-secondary px-1.5 py-0.5 rounded shrink-0">
          {node.node_type}
        </span>
        <div className="flex-1" />
        <div className="flex items-center gap-3 text-tx-secondary/70">
          {tokens > 0 && (
            <span className="flex items-center gap-1">
              <Cpu className="w-3 h-3" />{tokens.toLocaleString()}
            </span>
          )}
          <span className="flex items-center gap-1">
            <Clock className="w-3 h-3" />{formatDuration(node.duration_seconds)}
          </span>
          {err && node.error && (
            <span className="text-red-400 max-w-[10rem] truncate">{node.error}</span>
          )}
        </div>
      </div>
      {chunks.length > 0 && (
        <div className="mt-2 ml-4 flex flex-wrap gap-1.5">
          {chunks.map((c, idx) => (
            <span
              key={c.chunk_id || idx}
              className="font-mono text-[10px] bg-bg-card border border-line text-tx-secondary/80 px-1.5 py-0.5 rounded"
            >
              {c.section ? `${c.section} ` : ''}({c.chunk_id}) score={c.score ?? 0}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
