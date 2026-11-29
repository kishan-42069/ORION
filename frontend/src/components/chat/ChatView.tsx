import { useCallback, useEffect, useRef } from 'react'
import type { Conversation, Message } from '../../lib/types'
import { generateId } from '../../lib/utils'
import { useTask } from '../../hooks/useTask'
import { MessageList } from './MessageList'
import { ChatInput } from './ChatInput'

interface ChatViewProps {
  conversation: Conversation
  initialQuery?: string | null
  onInitialQueryConsumed?: () => void
  onAddMessage: (convId: string, msg: Message) => void
  onUpdateMessage: (convId: string, msgId: string, updates: Partial<Message>) => void
  onUpdateTitle: (convId: string, title: string) => void
}

export function ChatView({
  conversation,
  initialQuery,
  onInitialQueryConsumed,
  onAddMessage,
  onUpdateMessage,
  onUpdateTitle,
}: ChatViewProps) {
  const { state, isBusy, run } = useTask()
  const sentRef = useRef(false)

  const handleSend = useCallback(async (query: string) => {
    // User message
    onAddMessage(conversation.id, {
      id: generateId(),
      role: 'user',
      content: query,
      status: 'completed',
      timestamp: new Date(),
    })

    // Assistant placeholder
    const assistantId = generateId()
    onAddMessage(conversation.id, {
      id: assistantId,
      role: 'assistant',
      content: '',
      status: 'pending',
      timestamp: new Date(),
    })

    // Set title from first message
    if (conversation.messages.length === 0) {
      onUpdateTitle(conversation.id, query)
    }

    // Run task
    try {
      const outcome = await run(query)
      if (outcome) {
        onUpdateMessage(conversation.id, assistantId, {
          content: outcome.result.final_answer || '(No answer returned.)',
          status: outcome.result.status === 'completed' ? 'completed' : 'failed',
          taskId: outcome.result.task_id,
          taskResult: outcome.result,
          trace: outcome.trace ?? undefined,
        })
      }
    } catch {
      onUpdateMessage(conversation.id, assistantId, {
        content: 'The request failed. Please verify the ORION server is running and try again.',
        status: 'failed',
      })
    }
  }, [conversation.id, conversation.messages.length, run, onAddMessage, onUpdateMessage, onUpdateTitle])

  // Auto-send initial query (from welcome screen suggestion click)
  useEffect(() => {
    if (initialQuery && !sentRef.current) {
      sentRef.current = true
      onInitialQueryConsumed?.()
      void handleSend(initialQuery)
    }
  }, [initialQuery, handleSend, onInitialQueryConsumed])

  return (
    <div className="flex flex-col h-full">
      {/* Thin title bar */}
      <div className="h-14 border-b border-line flex items-center px-6 shrink-0">
        <h2 className="text-sm font-medium text-tx-primary truncate">{conversation.title}</h2>
        {state.phase === 'error' && (
          <span className="ml-auto text-xs text-red-400 shrink-0">Error: {state.error}</span>
        )}
      </div>

      {/* Messages */}
      <MessageList messages={conversation.messages} taskPhase={state.phase} />

      {/* Input */}
      <div className="border-t border-line p-4 shrink-0">
        <div className="max-w-3xl mx-auto">
          <ChatInput onSend={handleSend} disabled={isBusy} />
        </div>
      </div>
    </div>
  )
}
