import { useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { ArrowUp, Bot, Plus, RotateCcw, Sparkles, Trash2, User } from 'lucide-react'
import { type FormEvent, type ReactNode, useEffect, useState } from 'react'
import { Button, Card, Spinner } from '../components/ui'
import { api, type Depth, type Plan, type PlannerView } from '../lib/api'

const SESSION_KEY = 'planner_session'

type Msg = { role: 'user' | 'assistant'; content: ReactNode }

const DEPTHS: { id: Depth; label: string; hint: string }[] = [
  { id: 'quick', label: 'Quick', hint: '≤3 questions · no gap loop · ~12 LLM calls' },
  { id: 'standard', label: 'Standard', hint: '≤5 questions · 1 gap loop · ~30 LLM calls' },
  { id: 'deep', label: 'Deep', hint: '≤6 questions · 2 gap loops · ~45 LLM calls' },
]

export default function NewResearch() {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [view, setView] = useState<PlannerView | null>(null)
  const [messages, setMessages] = useState<Msg[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // restore an in-progress planner session after a refresh (state lives in the checkpointer)
  useEffect(() => {
    const sid = localStorage.getItem(SESSION_KEY)
    if (!sid) return
    api
      .getPlanner(sid)
      .then((v) => {
        if (v.stage === 'started') localStorage.removeItem(SESSION_KEY)
        else apply(v)
      })
      .catch(() => localStorage.removeItem(SESSION_KEY))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function apply(v: PlannerView) {
    setView(v)
    localStorage.setItem(SESSION_KEY, v.session_id)
    if (v.stage === 'clarify' || v.stage === 'redirect') {
      setMessages((m) => [
        ...m,
        {
          role: 'assistant',
          content: (
            <div className="space-y-2">
              <p>{v.message}</p>
              {v.questions && v.questions.length > 0 && (
                <ol className="list-decimal space-y-1 pl-5">
                  {v.questions.map((q) => (
                    <li key={q}>{q}</li>
                  ))}
                </ol>
              )}
            </div>
          ),
        },
      ])
    }
    if (v.stage === 'review') {
      setMessages((m) => [...m, { role: 'assistant', content: 'Here is the research plan. Edit anything, pick a depth, and start.' }])
    }
    if (v.stage === 'started' && v.research_id) {
      localStorage.removeItem(SESSION_KEY)
      qc.invalidateQueries({ queryKey: ['research'] })
      navigate({ to: '/research/$id', params: { id: v.research_id } })
    }
  }

  async function run(userText: string | null, call: () => Promise<PlannerView>) {
    setError(null)
    if (userText) setMessages((m) => [...m, { role: 'user', content: userText }])
    setBusy(true)
    try {
      apply(await call())
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault()
    const text = input.trim()
    if (!text || busy) return
    setInput('')
    if (!view) run(text, () => api.startPlanner(text))
    else run(text, () => api.answer(view.session_id, text))
  }

  function reset() {
    localStorage.removeItem(SESSION_KEY)
    setView(null)
    setMessages([])
    setError(null)
  }

  const canType = !view || view.stage === 'clarify' || view.stage === 'redirect'

  return (
    <div className="mx-auto flex h-full max-w-3xl flex-col px-6">
      {!view && messages.length === 0 ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-3 text-center">
          <Sparkles className="h-8 w-8 text-indigo-600" />
          <h1 className="text-3xl font-semibold tracking-tight">What should we research?</h1>
          <p className="max-w-md text-zinc-500">
            A planner agent asks a few questions, then a team of researcher, analyst and writer agents builds a
            cited report.
          </p>
        </div>
      ) : (
        <div className="flex-1 space-y-6 overflow-y-auto py-8">
          {messages.map((m, i) => (
            <Bubble key={i} role={m.role}>
              {m.content}
            </Bubble>
          ))}
          {view?.stage === 'review' && view.plan && (
            <PlanEditor
              key={JSON.stringify(view.plan)}
              initial={view.plan}
              busy={busy}
              onApprove={(plan, depth) => run(null, () => api.approve(view.session_id, plan, depth))}
              onRevise={(fb) => run(`Revise: ${fb}`, () => api.revise(view.session_id, fb))}
            />
          )}
          {busy && (
            <Bubble role="assistant">
              <span className="flex items-center gap-2 text-zinc-500">
                <Spinner /> Thinking…
              </span>
            </Bubble>
          )}
        </div>
      )}

      {error && <div className="mb-2 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</div>}

      <div className="pb-6 pt-2">
        {canType ? (
          <form onSubmit={submit} className="flex items-end gap-2 rounded-2xl border border-zinc-300 bg-white p-2 shadow-sm">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) submit(e)
              }}
              rows={view ? 3 : 2}
              placeholder={view ? 'Answer the questions…' : 'e.g. The state of solid-state batteries for EVs'}
              className="flex-1 resize-none bg-transparent px-2 py-1.5 text-sm outline-none"
            />
            <Button type="submit" disabled={busy || !input.trim()} className="h-9 w-9 !p-0">
              <ArrowUp className="h-4 w-4" />
            </Button>
          </form>
        ) : null}
        {view && (
          <button onClick={reset} className="mt-2 flex items-center gap-1 text-xs text-zinc-400 hover:text-zinc-600">
            <RotateCcw className="h-3 w-3" /> Start over
          </button>
        )}
      </div>
    </div>
  )
}

function Bubble({ role, children }: { role: Msg['role']; children: ReactNode }) {
  const user = role === 'user'
  return (
    <div className={`flex gap-3 ${user ? 'flex-row-reverse' : ''}`}>
      <div
        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full ${user ? 'bg-zinc-200' : 'bg-indigo-600 text-white'}`}
      >
        {user ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
      </div>
      <div
        className={`max-w-[85%] whitespace-pre-wrap rounded-2xl px-4 py-2.5 text-sm ${user ? 'bg-zinc-200/70' : 'bg-white border border-zinc-200'}`}
      >
        {children}
      </div>
    </div>
  )
}

function PlanEditor({
  initial,
  busy,
  onApprove,
  onRevise,
}: {
  initial: Plan
  busy: boolean
  onApprove: (plan: Plan, depth: Depth) => void
  onRevise: (feedback: string) => void
}) {
  const [plan, setPlan] = useState<Plan>(initial)
  const [depth, setDepth] = useState<Depth>('standard')
  const [feedback, setFeedback] = useState('')
  const setQ = (i: number, v: string) =>
    setPlan((p) => ({ ...p, questions: p.questions.map((q, j) => (j === i ? v : q)) }))

  return (
    <Card className="ml-11 space-y-4 p-5">
      <div>
        <label className="text-xs font-medium uppercase tracking-wide text-zinc-400">Title</label>
        <input
          value={plan.title}
          onChange={(e) => setPlan({ ...plan, title: e.target.value })}
          className="mt-1 w-full rounded-lg border border-zinc-300 px-3 py-2 text-sm font-medium"
        />
      </div>
      <div>
        <label className="text-xs font-medium uppercase tracking-wide text-zinc-400">Description</label>
        <textarea
          value={plan.description}
          onChange={(e) => setPlan({ ...plan, description: e.target.value })}
          rows={2}
          className="mt-1 w-full rounded-lg border border-zinc-300 px-3 py-2 text-sm"
        />
      </div>
      <div>
        <label className="text-xs font-medium uppercase tracking-wide text-zinc-400">Research questions</label>
        <div className="mt-1 space-y-2">
          {plan.questions.map((q, i) => (
            <div key={i} className="flex gap-2">
              <span className="w-5 pt-2 text-right text-xs text-zinc-400">{i + 1}.</span>
              <input value={q} onChange={(e) => setQ(i, e.target.value)} className="flex-1 rounded-lg border border-zinc-300 px-3 py-1.5 text-sm" />
              <Button
                variant="ghost"
                className="!px-2"
                onClick={() => setPlan({ ...plan, questions: plan.questions.filter((_, j) => j !== i) })}
              >
                <Trash2 className="h-4 w-4" />
              </Button>
            </div>
          ))}
          <Button variant="ghost" onClick={() => setPlan({ ...plan, questions: [...plan.questions, ''] })}>
            <Plus className="h-4 w-4" /> Add question
          </Button>
        </div>
      </div>
      <div>
        <label className="text-xs font-medium uppercase tracking-wide text-zinc-400">Depth</label>
        <div className="mt-1 grid grid-cols-3 gap-2">
          {DEPTHS.map((d) => (
            <button
              key={d.id}
              onClick={() => setDepth(d.id)}
              className={`rounded-lg border px-3 py-2 text-left ${depth === d.id ? 'border-indigo-500 bg-indigo-50' : 'border-zinc-200 hover:bg-zinc-50'}`}
            >
              <div className="text-sm font-medium">{d.label}</div>
              <div className="text-xs text-zinc-500">{d.hint}</div>
            </button>
          ))}
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2 border-t border-zinc-100 pt-4">
        <Button
          disabled={busy || plan.questions.filter((q) => q.trim()).length === 0}
          onClick={() => onApprove({ ...plan, questions: plan.questions.filter((q) => q.trim()) }, depth)}
        >
          <Sparkles className="h-4 w-4" /> Start research
        </Button>
        <input
          value={feedback}
          onChange={(e) => setFeedback(e.target.value)}
          placeholder="…or tell the planner what to change"
          className="min-w-48 flex-1 rounded-lg border border-zinc-300 px-3 py-2 text-sm"
        />
        <Button variant="secondary" disabled={busy || !feedback.trim()} onClick={() => onRevise(feedback.trim())}>
          Revise plan
        </Button>
      </div>
    </Card>
  )
}
