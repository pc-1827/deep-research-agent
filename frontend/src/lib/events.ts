import { useEffect, useState } from 'react'
import type { ResearchEvent } from './api'

export interface TimelineItem {
  id: string
  text: string
  kind: 'plan' | 'gap' | 'phase'
  status: 'pending' | 'in_progress' | 'done'
}

export interface SourceCard {
  id: number
  url: string
  title: string | null
  favicon: string | null
  snippet: string | null
}

export type FeedItem =
  | { id: number; kind: 'search'; query: string; at: string }
  | { id: number; kind: 'sources'; sources: SourceCard[]; at: string }
  | { id: number; kind: 'log'; agent: string; message: string; at: string }
  | { id: number; kind: 'status'; status: string; message?: string; at: string }
  | { id: number; kind: 'error'; message: string; at: string }

export interface LiveState {
  lastId: number
  timeline: TimelineItem[]
  feed: FeedItem[]
  sources: SourceCard[]
  status: string | null
  connected: boolean
}

const EMPTY: LiveState = { lastId: 0, timeline: [], feed: [], sources: [], status: null, connected: false }
const TYPES = ['status', 'timeline', 'search', 'sources', 'agent_log', 'report_ready', 'error']

function mergeTimeline(current: TimelineItem[], patch: TimelineItem[]): TimelineItem[] {
  const next = [...current]
  for (const item of patch) {
    const i = next.findIndex((x) => x.id === item.id)
    if (i >= 0) next[i] = { ...next[i], ...item }
    else next.push(item)
  }
  // questions first (in arrival order), then phases in pipeline order
  const order = ['phase:analysis', 'phase:outline', 'phase:writing', 'phase:editing']
  return [
    ...next.filter((x) => x.kind !== 'phase'),
    ...next.filter((x) => x.kind === 'phase').sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id)),
  ]
}

export function reduce(state: LiveState, ev: ResearchEvent): LiveState {
  if (ev.id <= state.lastId) return state // replay after reconnect
  const s = { ...state, lastId: ev.id }
  const p = ev.payload
  const at = ev.created_at
  switch (ev.type) {
    case 'timeline':
      s.timeline = mergeTimeline(s.timeline, p.items)
      break
    case 'search':
      s.feed = [...s.feed, { id: ev.id, kind: 'search', query: p.query, at }]
      break
    case 'sources':
      s.feed = [...s.feed, { id: ev.id, kind: 'sources', sources: p.sources, at }]
      s.sources = [...s.sources, ...p.sources]
      break
    case 'agent_log':
      s.feed = [...s.feed, { id: ev.id, kind: 'log', agent: p.agent, message: p.message, at }]
      break
    case 'status':
      s.status = p.status
      s.feed = [...s.feed, { id: ev.id, kind: 'status', status: p.status, message: p.message, at }]
      break
    case 'error':
      s.feed = [...s.feed, { id: ev.id, kind: 'error', message: p.message, at }]
      break
  }
  return s
}

/** Live research events over SSE. EventSource reconnects with Last-Event-ID automatically. */
export function useResearchEvents(id: string, onEvent?: (ev: ResearchEvent) => void): LiveState {
  const [state, setState] = useState<LiveState>(EMPTY)

  useEffect(() => {
    setState(EMPTY)
    const es = new EventSource(`/api/research/${id}/events`)
    const handler = (e: MessageEvent) => {
      const ev: ResearchEvent = JSON.parse(e.data)
      setState((s) => reduce(s, ev))
      onEvent?.(ev)
    }
    TYPES.forEach((t) => es.addEventListener(t, handler as EventListener))
    es.onopen = () => setState((s) => ({ ...s, connected: true }))
    es.onerror = () => setState((s) => ({ ...s, connected: false }))
    return () => es.close()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])

  return state
}
