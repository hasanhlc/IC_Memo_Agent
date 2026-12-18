import React, { useEffect, useRef, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { KV, Panel, Stat, StatGrid, Tag } from './ui'
import { money, mult, pct } from '../lib/format'

const ZONE_COLORS = {
  loss: '#e7b9bf',
  sub_hurdle: '#e7d898',
  target: '#b7d2bc',
  outlier: '#cbc2e8',
}

const VERDICT_TONE = {
  'İskontolu / Cazip': 'sage',
  'Makul / Pazarlık Bandında': 'butter',
  'Pahalı / Yüksek Çarpan Primi': 'blush',
}

function McTooltip({ active, payload }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  return (
    <div className="rounded-md border border-line bg-panel px-2.5 py-2 text-[11.5px] shadow-sm">
      <div className="font-medium text-ink">{d.bucket_label} MOIC</div>
      <div className="num mt-0.5 text-ink-2">
        Olasılık: <span className="font-semibold text-ink">%{d.probability_pct.toFixed(1)}</span> ({d.trial_count} / 2.000)
      </div>
    </div>
  )
}

const buildInitialDraft = (vc) => ({
  pre_money_valuation_usd: vc.assumptions.pre_money_valuation_usd,
  ask_amount_usd: vc.assumptions.ask_amount_usd,
  exit_horizon_years: vc.assumptions.exit_horizon_years,
  exit_arr_multiple: vc.assumptions.exit_arr_multiple,
  future_dilution_pct: vc.assumptions.future_dilution_pct,
  liquidation_preference_multiple: vc.assumptions.liquidation_preference_multiple,
  target_moic_hurdle: vc.assumptions.target_moic_hurdle,
  pro_rata_participation: vc.assumptions.pro_rata_participation,
})

export default function ExitSimulator({ startup, baselineVcReturns, activeVcReturns, isCustomSim, onApplySimulation, onResetSimulation }) {
  const vc = activeVcReturns || baselineVcReturns
  const [draft, setDraft] = useState(() => buildInitialDraft(vc))
  const [isSimulating, setIsSimulating] = useState(false)
  const [simError, setSimError] = useState(null)
  const debounceRef = useRef(null)
  const abortRef = useRef(null)

  // Sync draft when baseline analysis changes or user resets
  useEffect(() => {
    if (!isCustomSim && baselineVcReturns) {
      setDraft(buildInitialDraft(baselineVcReturns))
      setSimError(null)
    }
  }, [baselineVcReturns, isCustomSim])

  useEffect(() => {
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current)
      if (abortRef.current) abortRef.current.abort()
    }
  }, [])

  if (!vc || !startup) return null

  const triggerSimulation = (nextDraft) => {
    if (debounceRef.current) clearTimeout(debounceRef.current)
    debounceRef.current = setTimeout(async () => {
      if (abortRef.current) abortRef.current.abort()
      const controller = new AbortController()
      abortRef.current = controller

      const cleanPayload = {
        ask_amount_usd: Math.max(1000, Number(nextDraft.ask_amount_usd) || startup.ask_amount_usd),
        pre_money_valuation_usd: Math.max(10000, Number(nextDraft.pre_money_valuation_usd) || startup.pre_money_valuation_usd),
        exit_horizon_years: Math.min(10, Math.max(2, parseInt(nextDraft.exit_horizon_years, 10) || 5)),
        exit_arr_multiple: Math.min(60, Math.max(1, Number(nextDraft.exit_arr_multiple) || 7.5)),
        future_dilution_pct: Math.min(85, Math.max(0, Number(nextDraft.future_dilution_pct) ?? 30)),
        liquidation_preference_multiple: Math.min(3, Math.max(0, Number(nextDraft.liquidation_preference_multiple) ?? 1.0)),
        target_moic_hurdle: Math.min(20, Math.max(1.2, Number(nextDraft.target_moic_hurdle) || 3.0)),
        pro_rata_participation: Boolean(nextDraft.pro_rata_participation),
      }

      setIsSimulating(true)
      setSimError(null)
      try {
        const res = await fetch('/api/simulate-deal', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ startup, deal_overrides: cleanPayload }),
          signal: controller.signal,
        })
        if (!res.ok) throw new Error(`Simülasyon hatası (${res.status})`)
        const data = await res.json()
        onApplySimulation?.(data)
      } catch (err) {
        if (err.name !== 'AbortError') {
          setSimError(err.message || 'Simülasyon hesaplanamadı.')
        }
      } finally {
        if (!controller.signal.aborted) setIsSimulating(false)
      }
    }, 200)
  }

  const updateField = (key, value) => {
    const next = { ...draft, [key]: value }
    setDraft(next)
    triggerSimulation(next)
  }

  const handleReset = () => {
    if (debounceRef.current) clearTimeout(debounceRef.current)
    if (abortRef.current) abortRef.current.abort()
    setIsSimulating(false)
    setSimError(null)
    if (baselineVcReturns) setDraft(buildInitialDraft(baselineVcReturns))
    onResetSimulation?.()
  }

  const baseScenario = vc.scenarios.find((s) => s.scenario_key === 'base') || vc.scenarios[1]
  const mc = vc.monte_carlo
  const cap = vc.cap_table
  const hurdle = vc.assumptions.target_moic_hurdle
  const verdictTone = VERDICT_TONE[vc.valuation_verdict] || 'neutral'
  const moicTone = baseScenario.moic >= hurdle ? 'sage' : baseScenario.moic >= 1.8 ? 'butter' : 'blush'
  const probTone = mc.prob_target_hurdle_pct >= 35 ? 'sage' : mc.prob_target_hurdle_pct >= 20 ? 'butter' : 'blush'
  const lossTone = mc.prob_loss_pct > 35 ? 'blush' : mc.prob_loss_pct < 20 ? 'sage' : 'peach'

  return (
    <div className="space-y-3">
      <StatGrid cols="md:grid-cols-3 xl:grid-cols-6">
        <Stat
          label={`Baz Çıkış (${vc.assumptions.exit_horizon_years}Y)`}
          value={mult(baseScenario.moic)}
          sub={`IRR ${pct(baseScenario.irr_pct, 1)}`}
          tone={moicTone}
        />
        <Stat
          label="Monte Carlo Medyan"
          value={mult(mc.median_moic)}
          sub={`P10 ${mult(mc.p10_moic, 1)} · P90 ${mult(mc.p90_moic, 1)}`}
        />
        <Stat
          label={`>=${hurdle.toFixed(1)}x Olasılığı`}
          value={pct(mc.prob_target_hurdle_pct, 1)}
          sub={`10x+ Turcorn ${pct(mc.prob_home_run_10x_pct, 1)}`}
          tone={probTone}
        />
        <Stat
          label="Anapara Kayıp Riski"
          value={pct(mc.prob_loss_pct, 1)}
          sub="<1.0x olasılığı"
          tone={lossTone}
        />
        <Stat
          label="Fon Çıkış Payı"
          value={pct(cap.exit_ownership_pct, 2)}
          sub={`giriş ${pct(cap.entry_ownership_pct, 2)}`}
        />
        <Stat
          label={`${hurdle.toFixed(1)}x Tavan Pre-Money`}
          value={vc.max_fair_pre_money_usd > 0 ? money(vc.max_fair_pre_money_usd) : 'Eşik altı'}
          sub={vc.valuation_verdict}
          tone={verdictTone}
        />
      </StatGrid>

      <Panel
        title="Term Sheet & Değerleme Pazarlık Simülatörü"
        right={
          <div className="flex items-center gap-2">
            <Tag tone={verdictTone}>{vc.valuation_verdict}</Tag>
            {isSimulating && <span className="text-[11px] text-lav-700">Hesaplanıyor…</span>}
            {isCustomSim && !isSimulating && <Tag tone="lav">Pazarlık Senaryosu Aktif</Tag>}
            {isCustomSim && (
              <button type="button" onClick={handleReset} className="btn h-6 px-2 text-[11px]">
                Varsayılana Sıfırla
              </button>
            )}
          </div>
        }
      >
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-8">
          <label className="block min-w-0 lg:col-span-2">
            <span className="mb-1 block truncate text-[11px] text-muted">Pre-Money ($)</span>
            <input
              type="number"
              step={250000}
              min={10000}
              value={draft.pre_money_valuation_usd}
              onChange={(e) => updateField('pre_money_valuation_usd', e.target.value)}
              className="inp num"
            />
          </label>
          <label className="block min-w-0 lg:col-span-2">
            <span className="mb-1 block truncate text-[11px] text-muted">Yatırım / Ticket ($)</span>
            <input
              type="number"
              step={100000}
              min={1000}
              value={draft.ask_amount_usd}
              onChange={(e) => updateField('ask_amount_usd', e.target.value)}
              className="inp num"
            />
          </label>
          <label className="block min-w-0">
            <span className="mb-1 block truncate text-[11px] text-muted">Çıkış Vadesi (Yıl)</span>
            <input
              type="number"
              step={1}
              min={2}
              max={10}
              value={draft.exit_horizon_years}
              onChange={(e) => updateField('exit_horizon_years', e.target.value)}
              className="inp num"
            />
          </label>
          <label className="block min-w-0">
            <span className="mb-1 block truncate text-[11px] text-muted">Çıkış ARR Çarpanı</span>
            <input
              type="number"
              step={0.5}
              min={1}
              max={60}
              value={draft.exit_arr_multiple}
              onChange={(e) => updateField('exit_arr_multiple', e.target.value)}
              className="inp num"
            />
          </label>
          <label className="block min-w-0">
            <span className="mb-1 block truncate text-[11px] text-muted">Gelecek Seyrelme %</span>
            <input
              type="number"
              step={2}
              min={0}
              max={85}
              value={draft.future_dilution_pct}
              onChange={(e) => updateField('future_dilution_pct', e.target.value)}
              className="inp num"
            />
          </label>
          <label className="block min-w-0">
            <span className="mb-1 block truncate text-[11px] text-muted">Hedef MOIC (x)</span>
            <input
              type="number"
              step={0.5}
              min={1.5}
              max={15}
              value={draft.target_moic_hurdle}
              onChange={(e) => updateField('target_moic_hurdle', e.target.value)}
              className="inp num"
            />
          </label>
        </div>

        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-2.5 text-[12px]">
          <div className="flex flex-wrap items-center gap-4">
            <label className="inline-flex cursor-pointer items-center gap-2 text-ink-2">
              <input
                type="checkbox"
                checked={Boolean(draft.pro_rata_participation)}
                onChange={(e) => updateField('pro_rata_participation', e.target.checked)}
                className="h-3.5 w-3.5 accent-lav-700"
              />
              <span>Sonraki turlarda Pro-Rata takip yatırımı yap (maks. 1.0x ek rezerv)</span>
            </label>

            <label className="inline-flex items-center gap-2 text-ink-2">
              <span className="text-muted">Tasfiye İmtiyazı:</span>
              <select
                value={draft.liquidation_preference_multiple}
                onChange={(e) => updateField('liquidation_preference_multiple', parseFloat(e.target.value))}
                className="inp h-6 w-auto px-2 py-0 text-[11.5px]"
              >
                <option value={0}>0x (Adi Hisse / Common)</option>
                <option value={1}>1.0x Non-Participating</option>
                <option value={1.5}>1.5x Non-Participating</option>
                <option value={2}>2.0x Non-Participating</option>
              </select>
            </label>
          </div>

          {simError && <span className="text-[11.5px] text-blush-700">{simError}</span>}
        </div>
      </Panel>

      <Panel
        title="Deterministik Çıkış (Exit) Senaryoları"
        right={`Toplam Yatırılan Fon Sermayesi: ${money(cap.total_capital_invested_usd)}`}
        bodyClass="overflow-x-auto"
      >
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="border-b border-line text-left text-[11px] text-muted">
              <th className="px-3 py-2 font-medium">Senaryo</th>
              <th className="px-3 py-2 text-right font-medium">Çıkış ARR</th>
              <th className="px-3 py-2 text-right font-medium">Çarpan</th>
              <th className="px-3 py-2 text-right font-medium">Çıkış Değeri</th>
              <th className="px-3 py-2 text-right font-medium">Fon Payı</th>
              <th className="px-3 py-2 text-right font-medium">Net Geri Dönüş</th>
              <th className="px-3 py-2 text-right font-medium">Net Kâr</th>
              <th className="px-3 py-2 text-right font-medium">MOIC</th>
              <th className="px-3 py-2 text-right font-medium">IRR</th>
              <th className="px-3 py-2 font-medium">Mekanizma</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {vc.scenarios.map((s) => {
              const sTone = s.moic >= hurdle ? 'sage' : s.moic >= 1.0 ? 'butter' : 'blush'
              return (
                <tr key={s.scenario_key} title={s.assumptions_note} className="hover:bg-paper/60">
                  <td className="px-3 py-2 font-medium text-ink">{s.scenario_name}</td>
                  <td className="num px-3 py-2 text-right">{money(s.projected_exit_arr_usd)}</td>
                  <td className="num px-3 py-2 text-right">{mult(s.applied_exit_multiple, 1)}</td>
                  <td className="num px-3 py-2 text-right">{money(s.exit_valuation_usd)}</td>
                  <td className="num px-3 py-2 text-right">{pct(s.fund_exit_ownership_pct, 2)}</td>
                  <td className="num px-3 py-2 text-right text-ink">{money(s.net_proceeds_usd)}</td>
                  <td className={`num px-3 py-2 text-right ${s.net_profit_usd >= 0 ? 'text-sage-700' : 'text-blush-700'}`}>
                    {money(s.net_profit_usd)}
                  </td>
                  <td className="num px-3 py-2 text-right">
                    <Tag tone={sTone}>{mult(s.moic)}</Tag>
                  </td>
                  <td className="num px-3 py-2 text-right">{pct(s.irr_pct, 1)}</td>
                  <td className="px-3 py-2">
                    {s.liquidation_preference_triggered ? (
                      <Tag tone="lav">İmtiyaz Koruması</Tag>
                    ) : (
                      <span className="text-[11.5px] text-muted">Adi Dönüşüm</span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </Panel>

      <div className="grid gap-3 lg:grid-cols-[1fr_320px]">
        <Panel
          title={`Monte Carlo MOIC Dağılımı · ${mc.trials.toLocaleString('tr-TR')} Senaryo`}
          right={
            <div className="flex flex-wrap items-center gap-2.5 text-[11px]">
              <span className="flex items-center gap-1">
                <span className="inline-block h-2 w-2 rounded-xs bg-blush-300" />
                &lt;1x Kayıp
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-2 w-2 rounded-xs bg-butter-300" />
                1–3x
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-2 w-2 rounded-xs bg-sage-300" />
                3–10x Hedef
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-2 w-2 rounded-xs bg-lav-300" />
                10x+ Turcorn
              </span>
            </div>
          }
          bodyClass="px-1 pb-2 pt-3"
        >
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={mc.distribution_buckets} margin={{ top: 6, right: 14, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#eee9df" vertical={false} />
                <XAxis
                  dataKey="bucket_label"
                  tick={{ fontSize: 11, fill: '#57534a' }}
                  tickLine={false}
                  axisLine={{ stroke: '#e8e3d9' }}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#8c877c' }}
                  tickLine={false}
                  axisLine={false}
                  width={44}
                  tickFormatter={(v) => `%${v}`}
                />
                <Tooltip content={<McTooltip />} cursor={{ fill: '#f7f5f0' }} />
                <Bar dataKey="probability_pct" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  {mc.distribution_buckets.map((entry) => (
                    <Cell key={entry.bucket_label} fill={ZONE_COLORS[entry.zone] || '#cbc2e8'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel title="Cap Table & Getiri Matematiği" bodyClass="">
          <KV
            rows={[
              ['Giriş Post-Money', money(vc.assumptions.post_money_valuation_usd)],
              ['Giriş Hisse Payı', pct(cap.entry_ownership_pct, 2)],
              ['Gelecek Seyrelme (ESOP dahil)', pct(cap.future_round_dilution_pct, 1)],
              ['Pro-Rata Takip Yatırımı', money(cap.follow_on_reserve_invested_usd)],
              ['Toplam Fon Maliyeti', money(cap.total_capital_invested_usd)],
              ['Çıkış Hisse Payı', pct(cap.exit_ownership_pct, 2)],
              ['Pay Koruma Oranı', pct(cap.ownership_retention_ratio_pct, 1)],
              ['1.0x Başabaş Çıkış Değeri', money(vc.breakeven_exit_valuation_usd)],
              [
                'Değerleme Primi / İskontosu',
                vc.valuation_premium_pct !== null
                  ? `${vc.valuation_premium_pct > 0 ? '+' : ''}${pct(vc.valuation_premium_pct, 1)}`
                  : '—',
                vc.valuation_premium_pct !== null && vc.valuation_premium_pct > 20
                  ? 'blush'
                  : vc.valuation_premium_pct !== null && vc.valuation_premium_pct < -10
                    ? 'sage'
                    : undefined,
              ],
              ['Beklenen Ort. MOIC / Kâr', `${mult(mc.mean_moic)} (${money(mc.expected_net_profit_usd)})`],
            ]}
          />
        </Panel>
      </div>

      <Panel title="Yatırım Komitesi Sözleşme & Pazarlık Önerileri" bodyClass="">
        <ul className="divide-y divide-line">
          {vc.ic_deal_structuring_notes.map((note) => {
            const idx = note.indexOf(':')
            const head = idx > 0 ? note.slice(0, idx) : 'Not'
            const body = idx > 0 ? note.slice(idx + 1).trim() : note
            const tone = /Cazip|Koruma Aktif|Dengeli/.test(head)
              ? 'sage'
              : /Uyarısı|Pazarlığı/.test(head)
                ? 'peach'
                : 'mist'
            return (
              <li key={note} className="flex items-start gap-2.5 px-3 py-2">
                <Tag tone={tone}>{head}</Tag>
                <span className="leading-snug text-ink-2">{body}</span>
              </li>
            )
          })}
        </ul>
      </Panel>
    </div>
  )
}
