import React, { useEffect, useMemo, useState } from 'react'
import InputForm from './components/InputForm'
import AgentProgressStepper, { PIPELINE_STEPS } from './components/AgentProgressStepper'
import FinancialCards, { FlagList, KpiGrid } from './components/FinancialCards'
import ExitSimulator from './components/ExitSimulator'
import ShapChart from './components/ShapChart'
import IcMemoReport, { DecisionStrip, SourcesPanel } from './components/IcMemoReport'
import { Dot, Panel } from './components/ui'

const DEFAULT_FORM = {
  company_name: 'Büyütech Teknoloji A.Ş.',
  sector: 'Otonom Algılama & ADAS Kamera Sistemleri',
  stage: 'Series A',
  location: 'ODTÜ Teknokent, Ankara',
  technology_summary:
    "Otomotiv OEM'leri (Togg, Ford Otosan vb.) için yapay zekâ tabanlı ADAS, Sürücü İzleme (DMS) ve Kabin İçi Algılama (OMS) akıllı kamera donanım/yazılım sistemleri.",
  academic_keywords: [
    'automotive ADAS driver monitoring camera',
    'in-cabin occupant monitoring computer vision',
    'edge AI automotive perception',
  ],
  founders_summary:
    'ODTÜ Bilgisayar ve Elektrik-Elektronik Mühendisliği mezunları Ömer Orkun Düztaş (CEO) ve Alparslan Işıklı (CTO); ODTÜ Teknokent çıkışlı, Turcorn 100 seçili.',
  founder_phd_count: 0,
  patent_count: 6,
  trl_claimed: 8,
  grants_received_usd: 392000,
  cash_balance_usd: 3200000,
  monthly_revenue_usd: 240000,
  monthly_gross_burn_usd: 310000,
  monthly_growth_rate_pct: 9.5,
  gross_margin_pct: 58.0,
  cac_usd: 45000,
  arpu_monthly_usd: 12000,
  monthly_churn_pct: 1.2,
  try_cost_ratio_pct: 62.0,
  fx_revenue_ratio_pct: 75.0,
  ask_amount_usd: 6000000,
  pre_money_valuation_usd: 30000000,
  tr_inflation_annual_pct: 42.0,
  usd_try_depreciation_annual_pct: 28.0,
  revenue_haircut_pct: 25.0,
}

const TABS = [
  ['ozet', 'Özet'],
  ['finans', 'Finans'],
  ['cikis', 'Çıkış & Getiri'],
  ['model', 'Model'],
  ['memo', 'Memo'],
  ['kaynak', 'Kaynaklar'],
]

const idleSteps = () => Object.fromEntries(PIPELINE_STEPS.map((s) => [s.id, { status: 'pending', detail: '' }]))

export default function App() {
  const [presets, setPresets] = useState([])
  const [selectedPresetId, setSelectedPresetId] = useState('')
  const [formData, setFormData] = useState(DEFAULT_FORM)
  const [preferredProvider, setPreferredProvider] = useState('gemini')
  const [health, setHealth] = useState(null)

  const [isLoading, setIsLoading] = useState(false)
  const [stepStates, setStepStates] = useState(idleSteps)
  const [result, setResult] = useState(null)
  const [liveDealSim, setLiveDealSim] = useState(null)
  const [error, setError] = useState(null)
  const [tab, setTab] = useState('ozet')

  useEffect(() => {
    const bootstrap = async () => {
      try {
        const [healthRes, presetsRes] = await Promise.all([fetch('/api/health'), fetch('/api/presets')])
        if (healthRes.ok) setHealth(await healthRes.json())
        if (presetsRes.ok) {
          const loaded = await presetsRes.json()
          setPresets(loaded)
          if (loaded.length) {
            setFormData(loaded[0].data)
            setSelectedPresetId(loaded[0].id)
          }
        }
      } catch {
        setError("API'ye bağlanılamadı (127.0.0.1:8000).")
      }
    }
    bootstrap()
  }, [])

  useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        e.preventDefault()
        document.getElementById('dd-form')?.requestSubmit()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const activeDetail = useMemo(() => {
    const running = PIPELINE_STEPS.map((s) => stepStates[s.id]).find((s) => s?.status === 'in_progress')
    return running?.detail || ''
  }, [stepStates])

  const handleSelectPreset = (preset) => {
    setFormData(preset.data)
    setSelectedPresetId(preset.id)
    setError(null)
  }

  const handleAnalyze = async (e) => {
    e.preventDefault()
    if (isLoading) return
    setIsLoading(true)
    setError(null)
    setResult(null)
    setLiveDealSim(null)
    setStepStates(idleSteps())

    try {
      const response = await fetch('/api/analyze/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...formData, preferred_provider: preferredProvider }),
      })
      if (!response.ok || !response.body) throw new Error(`API hatası (${response.status})`)

      const reader = response.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const events = buffer.split('\n\n')
        buffer = events.pop() || ''

        for (const chunk of events) {
          const line = chunk.split('\n').find((l) => l.startsWith('data: '))
          if (!line) continue
          const payload = JSON.parse(line.slice(6))
          if (payload.type === 'progress') {
            setStepStates((prev) => ({
              ...prev,
              [payload.step_id]: { status: payload.status, detail: payload.detail },
            }))
          } else if (payload.type === 'result') {
            setResult(payload.payload)
            setTab('ozet')
          } else if (payload.type === 'error') {
            throw new Error(payload.detail || 'Analiz başarısız.')
          }
        }
      }
    } catch (err) {
      setError(err.message || 'Beklenmeyen hata.')
    } finally {
      setIsLoading(false)
    }
  }

  const llm = health?.llm_configured
  const llmLabel = llm?.gemini ? 'Gemini' : llm?.openai ? 'OpenAI' : 'yerel sentez'
  const showPipeline = isLoading || result
  const effectiveResult = useMemo(() => {
    if (!result || !liveDealSim) return result
    return {
      ...result,
      financial_report: liveDealSim.financial_report,
      vc_returns: liveDealSim.vc_returns,
    }
  }, [result, liveDealSim])

  return (
    <div className="app-shell flex h-full flex-col">
      <header className="no-print flex h-11 shrink-0 items-center gap-3 border-b border-line bg-panel px-4">
        <div className="flex min-w-0 items-center gap-2">
          <span className="grid h-6 w-6 place-items-center rounded-md border border-lav-300 bg-lav-100 text-[10px] font-bold text-lav-700">
            IC
          </span>
          <span className="font-semibold text-ink">IC Memo</span>
          <span className="text-line-strong">/</span>
          <span className="truncate text-ink-2">{formData.company_name || 'Yeni vaka'}</span>
        </div>
        <div className="ml-auto flex items-center gap-4 text-[12px] text-muted">
          <span className="flex items-center gap-1.5">
            <Dot tone={health?.status === 'ok' ? 'sage' : 'blush'} />
            API
          </span>
          {health?.model_metrics?.roc_auc && (
            <span className="num hidden sm:inline">AUC {health.model_metrics.roc_auc.toFixed(3)}</span>
          )}
          <span className="hidden sm:inline">LLM: {llmLabel}</span>
        </div>
      </header>

      <div className="app-body flex min-h-0 flex-1 flex-col lg:flex-row">
        <aside className="no-print flex max-h-[46vh] w-full shrink-0 flex-col border-b border-line bg-panel lg:max-h-none lg:w-[340px] lg:border-b-0 lg:border-r">
          <InputForm
            formData={formData}
            setFormData={setFormData}
            presets={presets}
            selectedPresetId={selectedPresetId}
            onSelectPreset={handleSelectPreset}
            onDirty={() => setSelectedPresetId('custom')}
            onSubmit={handleAnalyze}
            isLoading={isLoading}
            preferredProvider={preferredProvider}
            setPreferredProvider={setPreferredProvider}
            llmConfigured={llm}
          />
        </aside>

        <main className="min-w-0 flex-1 overflow-y-auto">
          <div className="no-print sticky top-0 z-10 border-b border-line bg-paper/95 backdrop-blur">
            <nav className="flex h-10 items-end gap-1 px-4">
              {TABS.map(([id, label]) => {
                const active = tab === id
                return (
                  <button
                    key={id}
                    type="button"
                    disabled={!result}
                    onClick={() => setTab(id)}
                    className={`-mb-px h-9 border-b-2 px-2.5 text-[12.5px] transition-colors disabled:cursor-default disabled:text-line-strong ${
                      active && result
                        ? 'border-ink font-medium text-ink'
                        : 'border-transparent text-muted hover:text-ink-2'
                    }`}
                  >
                    {label}
                  </button>
                )
              })}
            </nav>
            {showPipeline && (
              <div className="flex h-8 items-center gap-4 border-t border-line px-4">
                <AgentProgressStepper stepStates={stepStates} />
                {isLoading && activeDetail && (
                  <span className="ml-auto hidden truncate text-[11.5px] text-muted lg:block">{activeDetail}</span>
                )}
              </div>
            )}
          </div>

          <div className="space-y-3 p-4">
            {error && (
              <div className="rounded-md border border-blush-300 bg-blush-100 px-3 py-2 text-blush-700">{error}</div>
            )}

            {!result && !isLoading && (
              <div className="grid h-[55vh] place-items-center text-center">
                <div>
                  <div className="font-medium text-ink-2">Analiz yok</div>
                  <div className="mt-1 text-muted">
                    Soldan bir vaka seçin, <span className="kbd">⌘</span> <span className="kbd">↵</span> ile çalıştırın.
                  </div>
                </div>
              </div>
            )}

            {!result && isLoading && (
              <div className="grid h-[55vh] place-items-center text-muted">Çalışıyor…</div>
            )}

            {effectiveResult && tab === 'ozet' && (
              <>
                <DecisionStrip result={effectiveResult} />
                <KpiGrid report={effectiveResult.financial_report} />
                <div className="grid gap-3 lg:grid-cols-[1.3fr_1fr]">
                  <Panel title="Yönetici özeti">
                    <p className="leading-relaxed text-ink-2">{effectiveResult.ic_memo.executive_summary}</p>
                  </Panel>
                  <Panel title="Sinyaller" bodyClass="">
                    <FlagList flags={effectiveResult.financial_report.financial_health_flags} />
                  </Panel>
                </div>
              </>
            )}

            {effectiveResult && tab === 'finans' && (
              <FinancialCards report={effectiveResult.financial_report} startup={effectiveResult.startup} />
            )}
            {effectiveResult && tab === 'cikis' && (
              <ExitSimulator
                startup={result.startup}
                baselineVcReturns={result.vc_returns}
                activeVcReturns={effectiveResult.vc_returns}
                isCustomSim={Boolean(liveDealSim)}
                onApplySimulation={(simData) => setLiveDealSim(simData)}
                onResetSimulation={() => setLiveDealSim(null)}
              />
            )}
            {effectiveResult && tab === 'model' && <ShapChart mlPrediction={effectiveResult.ml_prediction} />}
            {effectiveResult && tab === 'memo' && <IcMemoReport result={effectiveResult} />}
            {effectiveResult && tab === 'kaynak' && <SourcesPanel result={effectiveResult} />}
          </div>
        </main>
      </div>
    </div>
  )
}
