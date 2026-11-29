import { useCallback, useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { HealthResponse } from '../lib/types'

export type ConnectionStatus = 'connecting' | 'connected' | 'offline'

export function useHealth() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [status, setStatus] = useState<ConnectionStatus>('connecting')

  const check = useCallback(async () => {
    try {
      const h = await api.health()
      setHealth(h)
      setStatus('connected')
    } catch {
      setHealth(null)
      setStatus('offline')
    }
  }, [])

  useEffect(() => {
    check()
    const id = setInterval(check, 30_000)
    return () => clearInterval(id)
  }, [check])

  return { health, status }
}
