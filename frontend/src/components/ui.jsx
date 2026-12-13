import React from 'react'

const TAG_TONES = {
  sage: 'bg-sage-100 text-sage-700 border-sage-300',
  peach: 'bg-peach-100 text-peach-700 border-peach-300',
  lav: 'bg-lav-100 text-lav-700 border-lav-300',
  butter: 'bg-butter-100 text-butter-700 border-butter-300',
  mist: 'bg-mist-100 text-mist-700 border-mist-300',
  blush: 'bg-blush-100 text-blush-700 border-blush-300',
  neutral: 'bg-paper text-ink-2 border-line',
}

export const TEXT_TONES = {
  sage: 'text-sage-700',
  peach: 'text-peach-700',
  lav: 'text-lav-700',
  butter: 'text-butter-700',
  mist: 'text-mist-700',
  blush: 'text-blush-700',
}

export function Tag({ tone = 'neutral', children, className = '' }) {
  return (
    <span
      className={`inline-flex h-5 shrink-0 items-center whitespace-nowrap rounded border px-1.5 text-[11px] font-medium ${TAG_TONES[tone]} ${className}`}
    >
      {children}
    </span>
  )
}

export function Panel({ title, right, children, className = '', bodyClass = 'p-3' }) {
  return (
    <section className={`rounded-md border border-line bg-panel ${className}`}>
      {(title || right) && (
        <header className="flex min-h-9 flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-line px-3 py-1.5">
          <h3 className="shrink-0 text-[12px] font-medium text-ink-2">{title}</h3>
          {right && <div className="flex min-w-0 flex-wrap items-center gap-2 text-[11.5px] text-muted">{right}</div>}
        </header>
      )}
      <div className={bodyClass}>{children}</div>
    </section>
  )
}

export function Stat({ label, value, sub, tone }) {
  return (
    <div className="bg-panel px-3 py-2.5">
      <div className="text-[11px] text-muted">{label}</div>
      <div className={`num mt-0.5 text-[17px] font-semibold ${tone ? TEXT_TONES[tone] : 'text-ink'}`}>
        {value}
      </div>
      {sub && <div className="num mt-0.5 truncate text-[11px] text-muted">{sub}</div>}
    </div>
  )
}

export function StatGrid({ children, cols = 'md:grid-cols-3 xl:grid-cols-6' }) {
  return (
    <div className={`grid grid-cols-2 gap-px overflow-hidden rounded-md border border-line bg-line ${cols}`}>
      {children}
    </div>
  )
}

export function KV({ rows }) {
  return (
    <dl className="divide-y divide-line">
      {rows.map(([k, v, tone]) => (
        <div key={k} className="flex items-center justify-between gap-3 px-3 py-1.5">
          <dt className="text-muted">{k}</dt>
          <dd className={`num ${tone ? TEXT_TONES[tone] : 'text-ink'}`}>{v}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Dot({ tone = 'neutral' }) {
  const bg = {
    sage: 'bg-sage-700',
    blush: 'bg-blush-700',
    lav: 'bg-lav-700',
    butter: 'bg-butter-700',
    neutral: 'bg-line-strong',
  }[tone]
  return <span className={`inline-block h-1.5 w-1.5 shrink-0 rounded-full ${bg}`} />
}
