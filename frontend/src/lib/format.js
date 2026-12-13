export const money = (v) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—'
  const n = Number(v)
  const a = Math.abs(n)
  const s = n < 0 ? '-' : ''
  if (a >= 1e6) return `${s}$${(a / 1e6).toFixed(2)}M`
  if (a >= 1e3) return `${s}$${(a / 1e3).toFixed(1)}k`
  return `${s}$${a.toFixed(0)}`
}

export const pct = (v, d = 1) => (v === null || v === undefined ? '—' : `%${Number(v).toFixed(d)}`)

export const months = (v) => (v === null || v === undefined ? '∞' : `${Number(v).toFixed(1)} ay`)

export const mult = (v, d = 2) => (v === null || v === undefined ? '—' : `${Number(v).toFixed(d)}x`)

export const RISK_TONE = {
  Düşük: 'sage',
  Orta: 'butter',
  Yüksek: 'peach',
  Kritik: 'blush',
}

export const recommendationMeta = (rec) => {
  if (rec === 'YATIRIM (INVEST)') return { tone: 'sage', label: 'Yatırım' }
  if (rec === 'KOŞULLU TAKİP (WATCHLIST)') return { tone: 'butter', label: 'Koşullu takip' }
  return { tone: 'blush', label: 'Ret' }
}

export const scoreTone = (score) => (score >= 62 ? 'sage' : score >= 42 ? 'butter' : 'blush')

export const sentenceCase = (s) => {
  const lower = s.toLocaleLowerCase('tr-TR')
  return lower.charAt(0).toLocaleUpperCase('tr-TR') + lower.slice(1)
}
