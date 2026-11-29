import { useEffect, useRef, useState } from 'react'
import { ArrowUp } from 'lucide-react'
import { cn } from '../../lib/utils'

interface ChatInputProps {
  onSend: (query: string) => void
  disabled?: boolean
  autoFocus?: boolean
  placeholder?: string
}

export function ChatInput({
  onSend,
  disabled = false,
  autoFocus = false,
  placeholder = 'Ask anything\u2026',
}: ChatInputProps) {
  const [value, setValue] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    if (autoFocus) ref.current?.focus()
  }, [autoFocus])

  // Auto-resize
  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`
  }, [value])

  function submit() {
    const q = value.trim()
    if (!q || disabled) return
    onSend(q)
    setValue('')
    if (ref.current) ref.current.style.height = 'auto'
  }

  const canSend = value.trim().length > 0 && !disabled

  return (
    <div className="w-full">
      <div
        className={cn(
          'flex items-end gap-3 bg-bg-input border border-line rounded-xl px-4 py-3 transition-colors',
          !disabled && 'focus-within:border-tx-secondary/30',
        )}
      >
        <textarea
          ref={ref}
          value={value}
          onChange={e => setValue(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
          disabled={disabled}
          placeholder={placeholder}
          rows={1}
          className="flex-1 bg-transparent resize-none text-sm text-tx-primary placeholder-tx-secondary/50 outline-none leading-relaxed disabled:opacity-40"
          style={{ maxHeight: '200px' }}
        />
        <button
          onClick={submit}
          disabled={!canSend}
          className={cn(
            'shrink-0 w-8 h-8 rounded-lg flex items-center justify-center transition-all',
            canSend
              ? 'bg-accent text-bg-main hover:bg-accent/85 cursor-pointer'
              : 'bg-bg-card text-tx-secondary/30 cursor-not-allowed',
          )}
        >
          <ArrowUp className="w-4 h-4" />
        </button>
      </div>
      <p className="text-[11px] text-tx-secondary/40 mt-2 text-center">
        Enter to send&nbsp;&nbsp;&middot;&nbsp;&nbsp;Shift + Enter for a new line
      </p>
    </div>
  )
}
