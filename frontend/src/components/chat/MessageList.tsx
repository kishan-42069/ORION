import { useEffect, useRef } from 'react'
import type { Message } from '../../lib/types'
import type { TaskPhase } from '../../hooks/useTask'
import { MessageBubble } from './MessageBubble'
import { ReasoningIndicator } from './ReasoningIndicator'

interface MessageListProps {
  messages: Message[]
  taskPhase: TaskPhase
}

export function MessageList({ messages, taskPhase }: MessageListProps) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, taskPhase])

  const isBusy = taskPhase === 'submitting' || taskPhase === 'polling'

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="max-w-3xl mx-auto py-4">
        {messages.map(msg => (
          <MessageBubble key={msg.id} message={msg} />
        ))}
        {isBusy && (
          <div className="px-4">
            <ReasoningIndicator phase={taskPhase as 'submitting' | 'polling'} />
          </div>
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  )
}
