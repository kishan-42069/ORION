interface ReasoningIndicatorProps {
  phase: 'submitting' | 'polling'
}

export function ReasoningIndicator({ phase }: ReasoningIndicatorProps) {
  return (
    <div className="flex items-start gap-3 py-4 px-1">
      <div className="w-5 h-5 rounded bg-accent/10 border border-accent/20 flex items-center justify-center shrink-0 mt-0.5">
        <span className="text-accent text-[10px] font-semibold">O</span>
      </div>
      <div className="flex items-center gap-2.5 pt-0.5">
        <span className="flex gap-1">
          {[0, 1, 2].map(i => (
            <span
              key={i}
              className="block w-1.5 h-1.5 rounded-full bg-accent"
              style={{
                animation: 'bounce-dot 1.4s infinite ease-in-out',
                animationDelay: `${i * 180}ms`,
              }}
            />
          ))}
        </span>
        <span className="text-sm text-tx-secondary">
          {phase === 'submitting' ? 'Submitting task\u2026' : 'Reasoning\u2026'}
        </span>
      </div>
    </div>
  )
}
