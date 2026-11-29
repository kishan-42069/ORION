import { useCallback, useState } from 'react'
import { PanelLeft } from 'lucide-react'
import { useHealth } from './hooks/useHealth'
import { useConversations } from './hooks/useConversations'
import { Sidebar } from './components/layout/Sidebar'
import { WelcomeScreen } from './components/home/WelcomeScreen'
import { ChatView } from './components/chat/ChatView'
import { IngestPanel } from './components/documents/IngestPanel'
import type { View } from './lib/types'

export default function App() {
  const { health, status: connStatus } = useHealth()

  const {
    conversations,
    activeId,
    activeConversation,
    setActiveId,
    createConversation,
    addMessage,
    updateMessage,
    updateTitle,
    deleteConversation,
  } = useConversations()

  const [view,         setView]         = useState<View>('home')
  const [sidebarOpen,  setSidebarOpen]  = useState(true)
  const [pendingQuery, setPendingQuery] = useState<string | null>(null)

  // Open a brand-new conversation and navigate to chat
  const handleNewChat = useCallback(() => {
    createConversation()
    setView('chat')
  }, [createConversation])

  // Select existing conversation
  const handleSelect = useCallback((id: string) => {
    setActiveId(id)
    setView('chat')
  }, [setActiveId])

  // Welcome screen submission — create conversation then auto-send query
  const handleFirstMessage = useCallback((query: string) => {
    createConversation()
    setPendingQuery(query)
    setView('chat')
  }, [createConversation])

  return (
    <div className="flex h-screen bg-bg-main overflow-hidden">
      {/* Mobile hamburger — visible when sidebar is collapsed */}
      {!sidebarOpen && (
        <button
          onClick={() => setSidebarOpen(true)}
          className="fixed top-4 left-4 z-40 md:hidden p-2 bg-bg-card border border-line rounded-lg text-tx-secondary hover:text-tx-primary transition-colors"
        >
          <PanelLeft className="w-4 h-4" />
        </button>
      )}

      {/* Sidebar */}
      <Sidebar
        conversations={conversations}
        activeId={activeId}
        health={health}
        connectionStatus={connStatus}
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(v => !v)}
        onNewChat={handleNewChat}
        onSelectConversation={handleSelect}
        onDeleteConversation={deleteConversation}
        onOpenDocuments={() => setView('documents')}
      />

      {/* Main workspace */}
      <main className="flex-1 overflow-hidden min-w-0">
        {view === 'home' && (
          <WelcomeScreen onSubmit={handleFirstMessage} />
        )}

        {view === 'chat' && activeConversation && (
          <ChatView
            key={activeConversation.id}
            conversation={activeConversation}
            initialQuery={pendingQuery}
            onInitialQueryConsumed={() => setPendingQuery(null)}
            onAddMessage={addMessage}
            onUpdateMessage={updateMessage}
            onUpdateTitle={updateTitle}
          />
        )}

        {view === 'chat' && !activeConversation && (
          <WelcomeScreen onSubmit={handleFirstMessage} />
        )}

        {view === 'documents' && <IngestPanel />}
      </main>
    </div>
  )
}
