import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useParams } from '@tanstack/react-router'
import {
  AlertTriangle,
  BookOpen,
  Bot,
  CheckCircle2,
  Circle,
  Copy,
  Globe,
  Printer,
  Search,
  Trash2,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import 'katex/dist/katex.min.css'
import { Button, Card, Favicon, Spinner, StatusBadge } from '../components/ui'
import { api, type Research } from '../lib/api'
import { type FeedItem, type TimelineItem, useResearchEvents } from '../lib/events'
import { prepareMath } from '../lib/markdown'

export default function ResearchPage() {
  const { id } = useParams({ from: '/research/$id' })
  const { data: research, error } = useQuery({
    queryKey: ['research', id],
    queryFn: () => api.getResearch(id),
  })

  if (error) return <div className="p-10 text-red-600">{(error as Error).message}</div>
  if (!research) return <div className="flex h-full items-center justify-center"><Spinner className="h-6 w-6 text-indigo-600" /></div>
  return research.status === 'completed' ? <ReportView research={research} /> : <LiveView research={research} />
}

const AGENT_COLORS: Record<string, string> = {
  Researcher: 'bg-sky-100 text-sky-700',
  Analyst: 'bg-violet-100 text-violet-700',
  Outliner: 'bg-amber-100 text-amber-700',
  Writer: 'bg-emerald-100 text-emerald-700',
  Editor: 'bg-rose-100 text-rose-700',
  System: 'bg-zinc-100 text-zinc-700',
}

function LiveView({ research }: { research: Research }) {
  const qc = useQueryClient()
  const live = useResearchEvents(research.id, (ev) => {
    if (ev.type === 'status' || ev.type === 'report_ready') {
      qc.invalidateQueries({ queryKey: ['research', research.id] })
      qc.invalidateQueries({ queryKey: ['research'] })
      qc.invalidateQueries({ queryKey: ['usage'] })
    }
  })
  const elapsed = useElapsed(research.started_at, research.status === 'running')
  const feedEnd = useRef<HTMLDivElement>(null)
  useEffect(() => {
    feedEnd.current?.scrollIntoView({ behavior: "smooth" })
  }, [live.feed.length])

  const timeline: TimelineItem[] = live.timeline.length
    ? live.timeline
    : (research.plan?.questions ?? []).map((q, i) => ({ id: `q${i + 1}`, text: q, kind: 'plan', status: 'pending' }))

  return (
    <div className="flex h-full">
      <section className="flex w-80 shrink-0 flex-col border-r border-zinc-200 bg-white">
        <div className="border-b border-zinc-100 p-5">
          <div className="flex items-center justify-between">
            <StatusBadge status={research.status} />
            <span className="font-mono text-xs text-zinc-500">{elapsed}</span>
          </div>
          <h1 className="mt-3 font-semibold leading-snug">{research.title}</h1>
          <p className="mt-1 text-sm text-zinc-500">{research.description}</p>
        </div>
        <div className="flex-1 overflow-y-auto p-5">
          <Timeline items={timeline} />
        </div>
        <div className="border-t border-zinc-100 p-4 text-xs text-zinc-500">
          <div className="flex items-center justify-between">
            <span>{live.sources.length} sources · {Math.max(research.search_count, live.feed.filter((f) => f.kind === 'search').length)} searches</span>
            <div className="flex -space-x-1">
              {live.sources.slice(-6).map((s) => (
                <span key={s.id} className="rounded-full bg-white p-0.5 ring-1 ring-zinc-200">
                  <Favicon src={s.favicon} url={s.url} />
                </span>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center justify-between border-b border-zinc-200 bg-white px-6 py-3">
          <span className="text-sm font-medium">Live feed</span>
          <span className="flex items-center gap-2 text-xs text-zinc-500">
            <span className={`h-2 w-2 rounded-full ${live.connected ? 'bg-emerald-500' : 'bg-zinc-300'}`} />
            {live.connected ? 'connected' : 'reconnecting…'}
          </span>
        </div>
        <StatusBanner research={research} />
        <div className="flex-1 space-y-3 overflow-y-auto px-6 py-5">
          {live.feed.length === 0 && (
            <p className="text-sm text-zinc-400">
              {research.status === 'queued' ? 'Waiting for a worker to pick this up…' : 'Connecting…'}
            </p>
          )}
          {live.feed.map((item) => (
            <FeedRow key={item.id} item={item} />
          ))}
          <div ref={feedEnd} />
        </div>
      </section>
    </div>
  )
}

function StatusBanner({ research }: { research: Research }) {
  const qc = useQueryClient()
  const [busy, setBusy] = useState(false)
  if (research.status !== 'failed' && research.status !== 'paused_quota') return null
  const resume = async () => {
    setBusy(true)
    try {
      await api.resume(research.id)
      qc.invalidateQueries({ queryKey: ['research', research.id] })
    } finally {
      setBusy(false)
    }
  }
  const paused = research.status === 'paused_quota'
  return (
    <div className={`mx-6 mt-4 flex items-start gap-3 rounded-lg p-3 text-sm ${paused ? 'bg-amber-50 text-amber-800' : 'bg-red-50 text-red-800'}`}>
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="flex-1">
        <div className="font-medium">{paused ? 'Paused: LLM quota reached' : 'Research failed'}</div>
        <div className="mt-0.5 break-words opacity-80">{research.error}</div>
        <div className="mt-1 opacity-70">Progress is checkpointed. Resuming continues where it stopped.</div>
      </div>
      <Button variant="secondary" disabled={busy} onClick={resume}>
        Resume now
      </Button>
    </div>
  )
}

function Timeline({ items }: { items: TimelineItem[] }) {
  return (
    <ol className="space-y-3">
      {items.map((it) => (
        <li key={it.id} className="flex gap-3">
          <span className="mt-0.5">
            {it.status === 'done' ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-500" />
            ) : it.status === 'in_progress' ? (
              <Spinner className="h-4 w-4 text-indigo-600" />
            ) : (
              <Circle className="h-4 w-4 text-zinc-300" />
            )}
          </span>
          <div className="min-w-0">
            <div className={`text-sm ${it.kind === 'phase' ? 'font-medium' : ''} ${it.status === 'pending' ? 'text-zinc-400' : 'text-zinc-800'}`}>
              {it.text}
            </div>
            {it.kind === 'gap' && <div className="text-xs text-violet-600">added by the Analyst (gap)</div>}
          </div>
        </li>
      ))}
    </ol>
  )
}

function FeedRow({ item }: { item: FeedItem }) {
  if (item.kind === 'log') {
    return (
      <div className="flex items-start gap-3">
        <span className={`mt-0.5 inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-xs font-medium ${AGENT_COLORS[item.agent] ?? AGENT_COLORS.System}`}>
          <Bot className="h-3 w-3" /> {item.agent}
        </span>
        <span className="text-sm text-zinc-700">{item.message}</span>
      </div>
    )
  }
  if (item.kind === 'search') {
    return (
      <div className="flex items-center gap-2 pl-1 text-sm text-zinc-500">
        <Search className="h-3.5 w-3.5" /> <span className="italic">{item.query}</span>
      </div>
    )
  }
  if (item.kind === 'sources') {
    return (
      <div className="grid gap-2 pl-6 sm:grid-cols-2">
        {item.sources.map((s) => (
          <a key={s.id} href={s.url} target="_blank" rel="noreferrer" className="block">
            <Card className="h-full p-3 transition-colors hover:border-indigo-300">
              <div className="flex items-center gap-2">
                <Favicon src={s.favicon} url={s.url} />
                <span className="truncate text-sm font-medium">{s.title || s.url}</span>
              </div>
              <div className="mt-1 truncate text-xs text-zinc-400">{hostname(s.url)}</div>
              {s.snippet && <p className="mt-1.5 line-clamp-2 text-xs text-zinc-500">{s.snippet}</p>}
            </Card>
          </a>
        ))}
      </div>
    )
  }
  if (item.kind === 'error') {
    return <div className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{item.message}</div>
  }
  return (
    <div className="flex items-center gap-2 text-xs uppercase tracking-wide text-zinc-400">
      <span className="h-px flex-1 bg-zinc-200" /> {item.status.replace('_', ' ')} <span className="h-px flex-1 bg-zinc-200" />
    </div>
  )
}

function ReportView({ research }: { research: Research }) {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const { data: report } = useQuery({ queryKey: ['report', research.id], queryFn: () => api.getReport(research.id) })
  const [copied, setCopied] = useState(false)
  const minutes = useMemo(() => {
    if (!research.started_at || !research.completed_at) return null
    return Math.max(1, Math.round((+new Date(research.completed_at) - +new Date(research.started_at)) / 60000))
  }, [research])

  if (!report) return <div className="flex h-full items-center justify-center"><Spinner className="h-6 w-6 text-indigo-600" /></div>

  const remove = async () => {
    if (!confirm('Delete this research and its knowledge base?')) return
    await api.remove(research.id)
    qc.invalidateQueries({ queryKey: ['research'] })
    navigate({ to: '/' })
  }

  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      <div className="no-print mb-8 flex flex-wrap items-center gap-2 text-sm text-zinc-500">
        <BookOpen className="h-4 w-4" />
        <span>
          {report.sources.length} cited sources · {research.search_count} searches · {research.depth}
          {minutes ? ` · ${minutes} min` : ''}
        </span>
        <div className="ml-auto flex gap-1">
          <Button
            variant="ghost"
            onClick={async () => {
              await navigator.clipboard.writeText(report.markdown)
              setCopied(true)
              setTimeout(() => setCopied(false), 1500)
            }}
          >
            <Copy className="h-4 w-4" /> {copied ? 'Copied' : 'Markdown'}
          </Button>
          <Button variant="ghost" onClick={() => window.print()}>
            <Printer className="h-4 w-4" /> PDF
          </Button>
          <Button variant="danger" onClick={remove}>
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
      <article className="prose prose-zinc max-w-none prose-headings:tracking-tight prose-a:text-indigo-600 prose-a:no-underline hover:prose-a:underline prose-table:text-sm">
        <ReactMarkdown
          remarkPlugins={[remarkGfm, [remarkMath, { singleDollarTextMath: false }]]}
          rehypePlugins={[rehypeKatex]}
          components={{
            a: ({ href, children }) => (
              <a href={href} target="_blank" rel="noreferrer" className={/^\[\d+\]$/.test(String(children)) ? 'align-super text-xs' : ''}>
                {children}
              </a>
            ),
          }}
        >
          {prepareMath(report.markdown)}
        </ReactMarkdown>
      </article>
      <div className="no-print mt-10 flex items-center gap-2 border-t border-zinc-200 pt-4 text-xs text-zinc-400">
        <Globe className="h-3.5 w-3.5" /> Generated by Researcher, Analyst, Outliner, Writer and Editor agents on Gemini.
      </div>
    </div>
  )
}

function hostname(url: string) {
  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return url
  }
}

function useElapsed(start: string | null, ticking: boolean) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    if (!ticking) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [ticking])
  if (!start) return '--:--'
  const s = Math.max(0, Math.floor((now - new Date(start).getTime()) / 1000))
  const mm = String(Math.floor(s / 60)).padStart(2, '0')
  const ss = String(s % 60).padStart(2, '0')
  return `${mm}:${ss}`
}
