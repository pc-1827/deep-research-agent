import type { ButtonHTMLAttributes, ReactNode } from 'react'
import type { Status } from '../lib/api'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-indigo-600 text-white hover:bg-indigo-500 disabled:bg-indigo-300',
  secondary: 'bg-white text-zinc-800 border border-zinc-300 hover:bg-zinc-50 disabled:text-zinc-400',
  ghost: 'text-zinc-600 hover:bg-zinc-100 disabled:text-zinc-300',
  danger: 'text-red-600 hover:bg-red-50',
}

export function Button({
  variant = 'primary',
  className = '',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      {...props}
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed ${VARIANTS[variant]} ${className}`}
    />
  )
}

const STATUS_STYLE: Record<Status, string> = {
  queued: 'bg-zinc-100 text-zinc-700',
  running: 'bg-indigo-50 text-indigo-700',
  paused_quota: 'bg-amber-50 text-amber-700',
  failed: 'bg-red-50 text-red-700',
  completed: 'bg-emerald-50 text-emerald-700',
}

const STATUS_LABEL: Record<Status, string> = {
  queued: 'Queued',
  running: 'Running',
  paused_quota: 'Paused (quota)',
  failed: 'Failed',
  completed: 'Completed',
}

export function StatusBadge({ status }: { status: Status }) {
  return (
    <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${STATUS_STYLE[status] ?? ''}`}>
      {STATUS_LABEL[status] ?? status}
    </span>
  )
}

export function Card({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-xl border border-zinc-200 bg-white shadow-sm ${className}`}>{children}</div>
}

export function Spinner({ className = 'h-4 w-4' }: { className?: string }) {
  return (
    <span
      className={`inline-block animate-spin rounded-full border-2 border-current border-t-transparent ${className}`}
    />
  )
}

export function Favicon({ src, url }: { src?: string | null; url: string }) {
  let fallback = ''
  try {
    fallback = `https://www.google.com/s2/favicons?domain=${new URL(url).hostname}&sz=32`
  } catch {
    /* ignore bad urls */
  }
  return (
    <img
      src={src || fallback}
      onError={(e) => {
        if (fallback && e.currentTarget.src !== fallback) e.currentTarget.src = fallback
      }}
      alt=""
      className="h-4 w-4 shrink-0 rounded-sm"
    />
  )
}

export function timeAgo(iso: string | null | undefined): string {
  if (!iso) return ''
  const s = Math.round((Date.now() - new Date(iso).getTime()) / 1000)
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)}m ago`
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`
  return new Date(iso).toLocaleDateString()
}
