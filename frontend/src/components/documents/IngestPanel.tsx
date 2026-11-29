import { useState } from 'react'
import { FileText, Upload, Trash2, CheckCircle } from 'lucide-react'
import { cn } from '../../lib/utils'
import { api } from '../../lib/api'
import type { DocumentIngestResponse } from '../../lib/types'

interface IngestedDoc extends DocumentIngestResponse { title: string }

const FORMATS = ['markdown', 'txt'] as const

export function IngestPanel() {
  const [title,   setTitle]   = useState('')
  const [content, setContent] = useState('')
  const [format,  setFormat]  = useState<'markdown' | 'txt'>('markdown')
  const [loading, setLoading] = useState(false)
  const [error,   setError]   = useState<string | null>(null)
  const [docs,    setDocs]    = useState<IngestedDoc[]>([])

  async function handleIngest() {
    if (!title.trim() || !content.trim()) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.ingestDocument({ title: title.trim(), content: content.trim(), format })
      setDocs(prev => [{ ...res, title: title.trim() }, ...prev])
      setTitle('')
      setContent('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Ingestion failed.')
    } finally {
      setLoading(false)
    }
  }

  async function handleDelete(docId: string) {
    try {
      await api.deleteDocument(docId)
      setDocs(prev => prev.filter(d => d.document_id !== docId))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed.')
    }
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-2xl mx-auto py-10 px-6">
        <div className="mb-8">
          <h1 className="text-xl font-light text-tx-primary mb-1">Documents</h1>
          <p className="text-sm text-tx-secondary">
            Ingest context documents into the retrieval layer.
          </p>
        </div>

        <div className="space-y-4 mb-8">
          {/* Title */}
          <div>
            <label className="block text-xs text-tx-secondary mb-1.5">Title</label>
            <input
              type="text"
              value={title}
              onChange={e => setTitle(e.target.value)}
              placeholder="Document title"
              className="w-full bg-bg-input border border-line rounded-lg px-3 py-2.5 text-sm text-tx-primary placeholder-tx-secondary/40 outline-none focus:border-tx-secondary/30 transition-colors"
            />
          </div>

          {/* Format */}
          <div>
            <label className="block text-xs text-tx-secondary mb-1.5">Format</label>
            <div className="flex gap-2">
              {FORMATS.map(f => (
                <button
                  key={f}
                  onClick={() => setFormat(f)}
                  className={cn(
                    'px-3 py-1.5 rounded-lg text-xs border transition-colors',
                    format === f
                      ? 'border-accent text-accent bg-accent/5'
                      : 'border-line text-tx-secondary hover:text-tx-primary',
                  )}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>

          {/* Content */}
          <div>
            <label className="block text-xs text-tx-secondary mb-1.5">Content</label>
            <textarea
              value={content}
              onChange={e => setContent(e.target.value)}
              placeholder="Paste document content\u2026"
              rows={10}
              className="w-full bg-bg-input border border-line rounded-lg px-3 py-2.5 text-sm text-tx-primary placeholder-tx-secondary/40 outline-none focus:border-tx-secondary/30 transition-colors resize-none font-mono"
            />
          </div>

          {error && (
            <p className="text-xs text-red-400 bg-red-500/5 border border-red-500/20 rounded-lg px-3 py-2">
              {error}
            </p>
          )}

          <button
            onClick={handleIngest}
            disabled={loading || !title.trim() || !content.trim()}
            className="flex items-center gap-2 px-4 py-2.5 bg-accent text-bg-main rounded-lg text-sm font-medium hover:bg-accent/85 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            <Upload className="w-4 h-4" />
            {loading ? 'Ingesting\u2026' : 'Ingest document'}
          </button>
        </div>

        {/* Result list */}
        {docs.length > 0 && (
          <div>
            <p className="text-xs text-tx-secondary/60 uppercase tracking-wider font-medium mb-3">
              Ingested this session
            </p>
            <div className="space-y-2">
              {docs.map(doc => (
                <div
                  key={doc.document_id}
                  className="flex items-center gap-3 bg-bg-card border border-line rounded-lg px-4 py-3"
                >
                  <FileText className="w-4 h-4 text-tx-secondary shrink-0" />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm text-tx-primary truncate">{doc.title}</p>
                    <p className="text-xs text-tx-secondary">{doc.chunk_count} chunks &middot; {doc.status}</p>
                  </div>
                  <CheckCircle className="w-4 h-4 text-accent shrink-0" />
                  <button
                    onClick={() => handleDelete(doc.document_id)}
                    className="p-1 text-tx-secondary/50 hover:text-red-400 transition-colors"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
