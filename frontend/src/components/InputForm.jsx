import React, { useEffect, useState } from 'react'

const SECTORS = [
  'Otonom Algılama & ADAS Kamera Sistemleri',
  'Sunucusuz Veri Altyapısı (Serverless Redis & Vector DB)',
  'Kuantum İletişim & Uzay QKD Donanımı',
  'Hesaplamalı Holografi & Otomotiv 3D AR-HUD',
  'Biyoteknoloji & 3D/4D Biyobaskı Biyomürekkepleri',
  'Savunma & Havacılık Elektroniği',
  'Endüstriyel Yapay Zeka & Robotik',
]

// [key, label, suffix, step, isInt]
const TECH_FIELDS = [
  ['trl_claimed', 'TRL (beyan)', '/9', 1, true],
  ['founder_phd_count', 'PhD kurucu', '', 1, true],
  ['patent_count', 'Patent', '', 1, true],
  ['grants_received_usd', 'Hibe', '$', 5000],
]

const FIN_FIELDS = [
  ['cash_balance_usd', 'Nakit', '$', 5000],
  ['monthly_revenue_usd', 'MRR', '$', 500],
  ['monthly_gross_burn_usd', 'Brüt yakım / ay', '$', 1000],
  ['monthly_growth_rate_pct', 'Büyüme / ay', '%', 0.5],
  ['gross_margin_pct', 'Brüt marj', '%', 1],
  ['monthly_churn_pct', 'Churn / ay', '%', 0.1],
  ['cac_usd', 'CAC', '$', 250],
  ['arpu_monthly_usd', 'ARPU / ay', '$', 100],
  ['fx_revenue_ratio_pct', 'Döviz geliri', '%', 1],
]

const DEAL_FIELDS = [
  ['ask_amount_usd', 'Talep', '$', 25000],
  ['pre_money_valuation_usd', 'Pre-money', '$', 100000],
]

const MACRO_FIELDS = [
  ['try_cost_ratio_pct', 'TL gider payı', '%', 1],
  ['tr_inflation_annual_pct', 'TL enflasyon / yıl', '%', 1],
  ['usd_try_depreciation_annual_pct', 'Kur artışı / yıl', '%', 1],
  ['revenue_haircut_pct', 'Gelir şoku', '%', 1],
]

function Field({ label, span, children }) {
  return (
    <label className={`block min-w-0 ${span === 2 ? 'col-span-2' : ''}`}>
      <span className="mb-1 block truncate text-[11px] text-muted">{label}</span>
      {children}
    </label>
  )
}

function NumInput({ value, onChange, suffix, step }) {
  return (
    <div className="relative">
      <input
        type="number"
        step={step}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={`inp num ${suffix ? 'pr-7' : ''}`}
      />
      {suffix && (
        <span className="pointer-events-none absolute inset-y-0 right-2 flex items-center text-[11px] text-muted">
          {suffix}
        </span>
      )}
    </div>
  )
}

function Section({ title, children }) {
  return (
    <div className="border-b border-line px-4 py-3">
      <div className="mb-2 text-[10.5px] font-semibold uppercase tracking-[0.06em] text-muted">{title}</div>
      <div className="grid grid-cols-2 gap-x-2.5 gap-y-2">{children}</div>
    </div>
  )
}

export default function InputForm({
  formData,
  setFormData,
  presets,
  selectedPresetId,
  onSelectPreset,
  onDirty,
  onSubmit,
  isLoading,
  preferredProvider,
  setPreferredProvider,
  llmConfigured,
}) {
  const [kwRaw, setKwRaw] = useState((formData.academic_keywords || []).join(', '))

  useEffect(() => {
    if (selectedPresetId && selectedPresetId !== 'custom') {
      setKwRaw((formData.academic_keywords || []).join(', '))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPresetId])

  const set = (field, value) => {
    setFormData((prev) => ({ ...prev, [field]: value }))
    onDirty?.()
  }

  const setNum = (field, raw, isInt) => {
    const v = isInt ? parseInt(raw, 10) : parseFloat(raw)
    set(field, Number.isNaN(v) ? 0 : v)
  }

  const setKeywords = (raw) => {
    setKwRaw(raw)
    set(
      'academic_keywords',
      raw
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean),
    )
  }

  const numFields = (list) =>
    list.map(([key, label, suffix, step, isInt]) => (
      <Field key={key} label={label}>
        <NumInput
          value={formData[key]}
          suffix={suffix}
          step={step}
          onChange={(raw) => setNum(key, raw, isInt)}
        />
      </Field>
    ))

  const activePreset = presets.find((p) => p.id === selectedPresetId)

  return (
    <form id="dd-form" onSubmit={onSubmit} className="flex min-h-0 flex-1 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="border-b border-line px-4 py-3">
          <Field label="Vaka">
            <select
              className="inp"
              value={selectedPresetId || 'custom'}
              onChange={(e) => {
                const preset = presets.find((p) => p.id === e.target.value)
                if (preset) onSelectPreset(preset)
              }}
            >
              <option value="custom">Özel</option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.data.company_name} · {p.badge}
                </option>
              ))}
            </select>
          </Field>
          {activePreset?.source && (
            <p className="mt-1.5 text-[11px] leading-snug text-muted">{activePreset.source}</p>
          )}
        </div>

        <Section title="Şirket">
          <Field label="Ad" span={2}>
            <input
              className="inp"
              required
              value={formData.company_name}
              onChange={(e) => set('company_name', e.target.value)}
            />
          </Field>
          <Field label="Aşama">
            <select className="inp" value={formData.stage} onChange={(e) => set('stage', e.target.value)}>
              <option value="Pre-Seed">Pre-Seed</option>
              <option value="Seed">Seed</option>
              <option value="Series A">Series A</option>
            </select>
          </Field>
          <Field label="Konum">
            <input className="inp" value={formData.location} onChange={(e) => set('location', e.target.value)} />
          </Field>
          <Field label="Sektör" span={2}>
            <input
              className="inp"
              list="sector-options"
              value={formData.sector}
              onChange={(e) => set('sector', e.target.value)}
            />
            <datalist id="sector-options">
              {SECTORS.map((s) => (
                <option key={s} value={s} />
              ))}
            </datalist>
          </Field>
        </Section>

        <Section title="Teknoloji">
          <Field label="Özet" span={2}>
            <textarea
              rows={3}
              required
              className="txt"
              value={formData.technology_summary}
              onChange={(e) => set('technology_summary', e.target.value)}
            />
          </Field>
          <Field label="Literatür anahtar kelimeleri" span={2}>
            <input
              className="inp"
              value={kwRaw}
              placeholder="virgülle ayırın"
              onChange={(e) => setKeywords(e.target.value)}
            />
          </Field>
          <Field label="Kurucular" span={2}>
            <textarea
              rows={2}
              className="txt"
              value={formData.founders_summary}
              onChange={(e) => set('founders_summary', e.target.value)}
            />
          </Field>
          {numFields(TECH_FIELDS)}
        </Section>

        <Section title="Finans (USD)">{numFields(FIN_FIELDS)}</Section>
        <Section title="Tur">{numFields(DEAL_FIELDS)}</Section>
        <Section title="Makro stres">{numFields(MACRO_FIELDS)}</Section>
      </div>

      <div className="flex items-center gap-2 border-t border-line bg-panel px-4 py-3">
        <select
          className="inp w-[112px]"
          value={preferredProvider}
          onChange={(e) => setPreferredProvider(e.target.value)}
          title="LLM sağlayıcı (anahtar yoksa yerel sentez kullanılır)"
        >
          <option value="gemini">Gemini{llmConfigured?.gemini ? '' : ' · yok'}</option>
          <option value="openai">OpenAI{llmConfigured?.openai ? '' : ' · yok'}</option>
        </select>
        <button
          type="submit"
          disabled={isLoading}
          className="flex h-7 flex-1 items-center justify-center gap-2 rounded-[5px] bg-ink text-[12.5px] font-medium text-panel transition-colors hover:bg-ink-2 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isLoading ? 'Çalışıyor…' : 'Çalıştır'}
          {!isLoading && <span className="font-mono text-[10.5px] opacity-60">⌘↵</span>}
        </button>
      </div>
    </form>
  )
}
