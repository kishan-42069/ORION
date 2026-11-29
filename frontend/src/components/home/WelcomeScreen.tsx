import { ChatInput } from '../chat/ChatInput'

const SUGGESTIONS = [
  { title: 'Technical explanation', prompt: 'Explain a complex technical concept in depth.' },
  { title: 'Problem analysis',      prompt: 'Analyse and reason through a complex problem step by step.' },
  { title: 'Research & retrieval',  prompt: 'Research a topic using available context and sources.' },
]

interface WelcomeScreenProps {
  onSubmit: (query: string) => void
  disabled?: boolean
}

export function WelcomeScreen({ onSubmit, disabled = false }: WelcomeScreenProps) {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="w-full max-w-2xl">
        {/* Greeting */}
        <div className="mb-10 text-center">
          <h1 className="text-[2rem] font-light text-tx-primary mb-2.5 tracking-tight leading-tight">
            Hello, welcome to ORION.
          </h1>
          <p className="text-tx-secondary text-base font-light">
            An intelligent reasoning workspace.
          </p>
        </div>

        {/* Input */}
        <ChatInput onSend={onSubmit} disabled={disabled} autoFocus />

        {/* Suggestions */}
        <div className="mt-6 grid grid-cols-1 sm:grid-cols-3 gap-3">
          {SUGGESTIONS.map(s => (
            <button
              key={s.title}
              onClick={() => onSubmit(s.prompt)}
              disabled={disabled}
              className="text-left p-4 rounded-xl border border-line bg-bg-card hover:bg-bg-card/70 hover:border-tx-secondary/20 transition-all group disabled:opacity-40"
            >
              <p className="text-xs font-medium text-tx-secondary mb-1.5 group-hover:text-accent transition-colors">
                {s.title}
              </p>
              <p className="text-xs text-tx-secondary/60 leading-relaxed">
                {s.prompt}
              </p>
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
