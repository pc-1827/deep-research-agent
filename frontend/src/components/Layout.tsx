import { useQuery } from '@tanstack/react-query'
import { Link, Outlet, useRouterState } from '@tanstack/react-router'
import { AlertTriangle, Plus, Telescope } from 'lucide-react'
import { api } from '../lib/api'
import { StatusBadge, timeAgo } from './ui'

export default function Layout() {
  const path = useRouterState({ select: (s) => s.location.pathname })
  const { data: history = [] } = useQuery({
    queryKey: ['research'],
    queryFn: api.listResearch,
    refetchInterval: 5000,
  })
  const { data: usage = [] } = useQuery({ queryKey: ['usage'], queryFn: api.usage, refetchInterval: 15000 })
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: api.health })

  return (
    <div className="flex h-full">
      <aside className="no-print flex w-72 shrink-0 flex-col border-r border-zinc-200 bg-white">
        <div className="flex items-center gap-2 px-5 py-5">
          <div className="rounded-lg bg-indigo-600 p-1.5 text-white">
            <Telescope className="h-5 w-5" />
          </div>
          <div>
            <div className="font-semibold leading-tight">Deep Research</div>
            <div className="text-xs text-zinc-500">multi-agent · LangGraph · RAG</div>
          </div>
        </div>

        <div className="px-3">
          <Link
            to="/"
            className="flex items-center gap-2 rounded-lg border border-zinc-200 px-3 py-2 text-sm font-medium hover:bg-zinc-50"
          >
            <Plus className="h-4 w-4" /> New research
          </Link>
        </div>

        <div className="mt-5 px-5 text-xs font-medium uppercase tracking-wide text-zinc-400">History</div>
        <nav className="mt-2 flex-1 space-y-0.5 overflow-y-auto px-3 pb-3">
          {history.length === 0 && <p className="px-2 text-sm text-zinc-400">No research yet.</p>}
          {history.map((r) => {
            const active = path === `/research/${r.id}`
            return (
              <Link
                key={r.id}
                to="/research/$id"
                params={{ id: r.id }}
                className={`block rounded-lg px-2.5 py-2 ${active ? 'bg-indigo-50' : 'hover:bg-zinc-50'}`}
              >
                <div className="line-clamp-2 text-sm text-zinc-800">{r.title}</div>
                <div className="mt-1 flex items-center gap-2 text-xs text-zinc-400">
                  <StatusBadge status={r.status} /> {timeAgo(r.created_at)}
                </div>
              </Link>
            )
          })}
        </nav>

        <div className="border-t border-zinc-200 px-5 py-4 text-xs">
          {health && (!health.gemini_key || !health.exa_key) && (
            <div className="mb-3 flex gap-2 rounded-lg bg-amber-50 p-2 text-amber-800">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>
                Missing {[!health.gemini_key && 'GEMINI_API_KEY', !health.exa_key && 'EXA_API_KEY'].filter(Boolean).join(' & ')} in
                .env
              </span>
            </div>
          )}
          <div className="mb-2 font-medium uppercase tracking-wide text-zinc-400">Gemini usage today</div>
          {usage.map((u) => (
            <div key={u.model} className="mb-2">
              <div className="flex justify-between text-zinc-600">
                <span className="truncate">{u.model}</span>
                <span className={u.exhausted ? 'text-red-600' : ''}>
                  {u.requests}/{u.rpd}
                </span>
              </div>
              <div className="mt-1 h-1.5 rounded-full bg-zinc-100">
                <div
                  className={`h-1.5 rounded-full ${u.exhausted || u.requests >= u.rpd ? 'bg-red-500' : 'bg-indigo-500'}`}
                  style={{ width: `${Math.min(100, (u.requests / Math.max(u.rpd, 1)) * 100)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </aside>
      <main className="print-full min-w-0 flex-1 overflow-y-auto">
        <Outlet />
      </main>
    </div>
  )
}
