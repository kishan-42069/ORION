import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import type { TaskResult, TaskTrace } from '../lib/types'

export type TaskPhase = 'idle' | 'submitting' | 'polling' | 'done' | 'error'

export interface TaskState {
  phase: TaskPhase
  taskId?: string
  error?: string
}

export interface TaskRunResult {
  result: TaskResult
  trace: TaskTrace | null
}

const POLL_MS  = 1500
const MAX_POLLS = 200  // ~300 s max

export function useTask() {
  const [state, setState] = useState<TaskState>({ phase: 'idle' })
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)

  const clearPolling = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }
  }, [])

  // Clean up on unmount
  useEffect(() => () => clearPolling(), [clearPolling])

  const run = useCallback(async (query: string): Promise<TaskRunResult | null> => {
    setState({ phase: 'submitting' })
    clearPolling()

    try {
      const { task_id, status } = await api.submitTask({ query })
      if (status === 'completed' || status === 'failed') {
        const result = await api.getTaskResult(task_id)
        let trace: TaskTrace | null = null
        try { trace = await api.getTaskTrace(task_id) } catch { /* trace optional */ }
        setState({ phase: 'done', taskId: task_id })
        return { result, trace }
      }
      setState({ phase: 'polling', taskId: task_id })

      return new Promise<TaskRunResult | null>((resolve, reject) => {
        let attempts = 0

        intervalRef.current = setInterval(async () => {
          attempts++

          if (attempts > MAX_POLLS) {
            clearPolling()
            const msg = 'Task timed out after 300 seconds.'
            setState({ phase: 'error', error: msg })
            reject(new Error(msg))
            return
          }

          try {
            const result = await api.getTaskResult(task_id)

            if (result.status === 'completed' || result.status === 'failed') {
              clearPolling()
              let trace: TaskTrace | null = null
              try { trace = await api.getTaskTrace(task_id) } catch { /* trace optional */ }
              setState({ phase: 'done', taskId: task_id })
              resolve({ result, trace })
            }
          } catch (err) {
            clearPolling()
            const msg = err instanceof Error ? err.message : 'Request failed.'
            setState({ phase: 'error', error: msg })
            reject(err)
          }
        }, POLL_MS)
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Submission failed.'
      setState({ phase: 'error', error: msg })
      return null
    }
  }, [clearPolling])

  const reset = useCallback(() => {
    clearPolling()
    setState({ phase: 'idle' })
  }, [clearPolling])

  const isBusy = state.phase === 'submitting' || state.phase === 'polling'

  return { state, isBusy, run, reset }
}
