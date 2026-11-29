import { MessageSquare, Plus, FileText, Trash2, PanelLeft } from 'lucide-react'
import { cn } from '../../lib/utils'
import type { Conversation, HealthResponse } from '../../lib/types'
import type { ConnectionStatus } from '../../hooks/useHealth'

interface SidebarProps {
  conversations: Conversation[]
  activeId: string | null
  health: HealthResponse | null
  connectionStatus: ConnectionStatus
  isOpen: boolean
  onToggle: () => void
  onNewChat: () => void
  onSelectConversation: (id: string) => void
  onDeleteConversation: (id: string) => void
  onOpenDocuments: () => void
}

export function Sidebar({
  conversations,
  activeId,
  health,
  connectionStatus,
  isOpen,
  onToggle,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  onOpenDocuments,
}: SidebarProps) {
  return (
    <>
      {/* Mobile backdrop */}
      {isOpen && (
        <div
          className="fixed inset-0 z-20 bg-black/60 md:hidden"
          onClick={onToggle}
        />
      )}

      <aside
        className={cn(
          'fixed md:relative z-30 flex flex-col h-full bg-bg-sidebar border-r border-line shrink-0 transition-all duration-200 overflow-hidden',
          isOpen ? 'w-56' : 'w-0 md:w-14',
        )}
      >
        {/* Brand */}
        <div className="flex items-center justify-between px-3 h-14 border-b border-line shrink-0">
          <div className={cn('flex items-center gap-2.5 overflow-hidden', !isOpen && 'md:w-full md:justify-center')}>
            <div className="w-7 h-7 rounded-lg bg-accent/10 border border-accent/20 flex items-center justify-center shrink-0">
              <span className="text-accent text-xs font-semibold tracking-tight">O</span>
            </div>
            {isOpen && (
              <span className="text-tx-primary font-medium text-sm tracking-widest whitespace-nowrap">
                ORION
              </span>
            )}
          </div>
          {isOpen && (
            <button
              onClick={onToggle}
              className="p-1.5 rounded-md text-tx-secondary hover:text-tx-primary hover:bg-bg-card transition-colors"
            >
              <PanelLeft className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {/* Nav actions */}
        <div className="flex flex-col gap-0.5 p-2 border-b border-line shrink-0">
          <NavBtn icon={<Plus className="w-4 h-4" />} label="New Chat" isOpen={isOpen} onClick={onNewChat} accent />
          <NavBtn icon={<FileText className="w-4 h-4" />} label="Documents" isOpen={isOpen} onClick={onOpenDocuments} />
        </div>

        {/* Conversation list */}
        <div className="flex-1 overflow-y-auto p-2 space-y-px">
          {isOpen && conversations.length > 0 && (
            <p className="text-[10px] text-tx-secondary/60 uppercase tracking-wider px-2 py-2 font-medium">
              Recent
            </p>
          )}
          {conversations.map(conv => (
            <ConvItem
              key={conv.id}
              conv={conv}
              active={conv.id === activeId}
              isOpen={isOpen}
              onSelect={() => onSelectConversation(conv.id)}
              onDelete={() => onDeleteConversation(conv.id)}
            />
          ))}
        </div>

        {/* Footer — connection status */}
        <div className="p-3 border-t border-line shrink-0">
          <div className={cn('flex items-center gap-2 overflow-hidden', !isOpen && 'justify-center')}>
            <div
              className={cn(
                'w-1.5 h-1.5 rounded-full shrink-0 transition-colors',
                connectionStatus === 'connected'  ? 'bg-accent' :
                connectionStatus === 'connecting' ? 'bg-yellow-400 animate-pulse' :
                'bg-tx-secondary/50',
              )}
            />
            {isOpen && (
              <span className="text-xs text-tx-secondary truncate">
                {connectionStatus === 'connected' && health
                  ? health.model
                  : connectionStatus === 'connecting'
                  ? 'Connecting\u2026'
                  : 'Offline'}
              </span>
            )}
          </div>
        </div>
      </aside>
    </>
  )
}

function NavBtn({
  icon, label, isOpen, onClick, accent = false,
}: {
  icon: React.ReactNode
  label: string
  isOpen: boolean
  onClick: () => void
  accent?: boolean
}) {
  return (
    <button
      onClick={onClick}
      title={!isOpen ? label : undefined}
      className={cn(
        'flex items-center gap-2.5 w-full px-2.5 py-2 rounded-lg text-sm transition-colors',
        !isOpen && 'justify-center',
        accent
          ? 'text-accent hover:bg-accent/8'
          : 'text-tx-secondary hover:text-tx-primary hover:bg-bg-card',
      )}
    >
      {icon}
      {isOpen && <span>{label}</span>}
    </button>
  )
}

function ConvItem({
  conv, active, isOpen, onSelect, onDelete,
}: {
  conv: Conversation
  active: boolean
  isOpen: boolean
  onSelect: () => void
  onDelete: () => void
}) {
  if (!isOpen) return null

  return (
    <div className="group relative">
      <button
        onClick={onSelect}
        className={cn(
          'flex items-center gap-2 w-full text-left px-2.5 py-2 rounded-lg text-xs transition-colors pr-8',
          active
            ? 'bg-bg-card text-tx-primary'
            : 'text-tx-secondary hover:text-tx-primary hover:bg-bg-card/60',
        )}
      >
        <MessageSquare className="w-3.5 h-3.5 shrink-0 opacity-60" />
        <span className="truncate">{conv.title}</span>
      </button>
      <button
        onClick={e => { e.stopPropagation(); onDelete() }}
        className="absolute right-1.5 top-1/2 -translate-y-1/2 p-1 rounded opacity-0 group-hover:opacity-100 text-tx-secondary/50 hover:text-red-400 transition-all"
      >
        <Trash2 className="w-3 h-3" />
      </button>
    </div>
  )
}
