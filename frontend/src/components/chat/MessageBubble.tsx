import { memo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeHighlight from 'rehype-highlight'
import { Copy, Check } from 'lucide-react'
import { cn } from '../../lib/utils'
import type { Message } from '../../lib/types'
import { TracePanel } from '../trace/TracePanel'

export const MessageBubble = memo(function MessageBubble({ message }: { message: Message }) {
  if (message.role === 'user') return <UserBubble content={message.content} />
  return <AssistantBubble message={message} />
})

function UserBubble({ content }: { content: string }) {
  return (
    <div className="flex justify-end px-4 py-2">
      <div className="bg-bg-card border border-line rounded-2xl px-4 py-3 max-w-[75%] text-sm text-tx-primary leading-relaxed whitespace-pre-wrap">
        {content}
      </div>
    </div>
  )
}

function AssistantBubble({ message }: { message: Message }) {
  const [copied, setCopied] = useState(false)

  async function copy() {
    if (!message.content) return
    await navigator.clipboard.writeText(message.content)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  const isFailed = message.status === 'failed'
  const result   = message.taskResult

  return (
    <div className="px-4 py-4 group">
      {/* Row: avatar + name + confidence badge */}
      <div className="flex items-center gap-2 mb-3">
        <div className="w-5 h-5 rounded bg-accent/10 border border-accent/20 flex items-center justify-center shrink-0">
          <span className="text-accent text-[10px] font-semibold">O</span>
        </div>
        <span className="text-xs text-tx-secondary font-medium">ORION</span>

        {result && result.uncertainty_level && result.uncertainty_level !== 'none' && (
          <span
            className={cn(
              'ml-auto text-[10px] px-2 py-0.5 rounded-full border',
              result.uncertainty_level === 'high'
                ? 'border-yellow-500/30 text-yellow-500/70 bg-yellow-500/5'
                : 'border-line text-tx-secondary/60 bg-transparent',
            )}
          >
            {result.uncertainty_level} confidence
          </span>
        )}
      </div>

      {/* Content */}
      {isFailed ? (
        <p className="text-sm text-red-400/90 leading-relaxed">{message.content}</p>
      ) : (
        <div className="md-content text-sm">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            rehypePlugins={[rehypeHighlight]}
          >
            {message.content}
          </ReactMarkdown>
        </div>
      )}

      {/* Citations */}
      {result && result.citations.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {result.citations.map((cit, i) => (
            <span
              key={i}
              className="text-[11px] bg-bg-card border border-line text-tx-secondary/70 px-2 py-0.5 rounded font-mono"
            >
              [{cit.doc_index}] {cit.chunk_id.slice(0, 10)}\u2026
            </span>
          ))}
        </div>
      )}

      {/* Uncertainty reasons */}
      {result && result.uncertainty_reasons.length > 0 && (
        <div className="mt-2">
          {result.uncertainty_reasons.map((r, i) => (
            <p key={i} className="text-[11px] text-tx-secondary/60 italic">{r}</p>
          ))}
        </div>
      )}

      {/* Execution trace */}
      {message.trace && <TracePanel trace={message.trace} />}

      {/* Copy */}
      {!isFailed && message.content && (
        <button
          onClick={copy}
          className="mt-3 flex items-center gap-1.5 text-xs text-tx-secondary/40 hover:text-tx-secondary opacity-0 group-hover:opacity-100 transition-all"
        >
          {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      )}
    </div>
  )
}
