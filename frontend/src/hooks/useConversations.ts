import { useCallback, useEffect, useRef, useState } from 'react'
import type { Conversation, Message } from '../lib/types'
import { generateId, truncate } from '../lib/utils'

const STORAGE_KEY = 'orion-conversations'

function hydrate(raw: unknown): Conversation[] {
  if (!Array.isArray(raw)) return []
  return (raw as Array<Record<string, unknown>>).map(c => ({
    ...(c as object),
    createdAt: new Date(c['createdAt'] as string),
    messages: (c['messages'] as Array<Record<string, unknown>>).map(m => ({
      ...(m as object),
      timestamp: new Date(m['timestamp'] as string),
    })),
  })) as Conversation[]
}

function loadFromStorage(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    return hydrate(JSON.parse(raw))
  } catch { return [] }
}

function saveToStorage(conversations: Conversation[]) {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations)) } catch { /* storage full */ }
}

export function useConversations() {
  const [conversations, setConversations] = useState<Conversation[]>(loadFromStorage)
  const [activeId, setActiveId] = useState<string | null>(null)
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  // Debounced persist
  useEffect(() => {
    if (saveTimerRef.current) clearTimeout(saveTimerRef.current)
    saveTimerRef.current = setTimeout(() => saveToStorage(conversations), 400)
    return () => { if (saveTimerRef.current) clearTimeout(saveTimerRef.current) }
  }, [conversations])

  const createConversation = useCallback((): string => {
    const id = generateId()
    setConversations(prev => [{
      id,
      title: 'New conversation',
      messages: [],
      createdAt: new Date(),
    }, ...prev])
    setActiveId(id)
    return id
  }, [])

  const addMessage = useCallback((convId: string, msg: Message) => {
    setConversations(prev =>
      prev.map(c => c.id === convId ? { ...c, messages: [...c.messages, msg] } : c),
    )
  }, [])

  const updateMessage = useCallback((convId: string, msgId: string, updates: Partial<Message>) => {
    setConversations(prev =>
      prev.map(c =>
        c.id !== convId ? c : {
          ...c,
          messages: c.messages.map(m => m.id === msgId ? { ...m, ...updates } : m),
        },
      ),
    )
  }, [])

  const updateTitle = useCallback((convId: string, title: string) => {
    setConversations(prev =>
      prev.map(c => c.id === convId ? { ...c, title: truncate(title, 60) } : c),
    )
  }, [])

  const deleteConversation = useCallback((convId: string) => {
    setConversations(prev => prev.filter(c => c.id !== convId))
    setActiveId(prev => (prev === convId ? null : prev))
  }, [])

  const activeConversation = conversations.find(c => c.id === activeId) ?? null

  return {
    conversations,
    activeId,
    activeConversation,
    setActiveId,
    createConversation,
    addMessage,
    updateMessage,
    updateTitle,
    deleteConversation,
  }
}
