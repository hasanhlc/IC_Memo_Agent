import React from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { KV, Panel, Stat, StatGrid, Tag } from './ui'
import { RISK_TONE, money, months, mult, pct, sentenceCase } from '../lib/format'

const SERIES = [
  { key: 'post_invest_stressed_cash_usd', label: 'Yatırım sonrası (stres)', color: '#8db898' },
  { key: 'base_cash_usd', label: 'Mevcut (baz)', color: '#9e93cf' },
  { key: 'stressed_cash_usd', label: 'Mevcut (stres)', color: '#df9aa4', dash: '4 3' },
]

export function KpiGrid({ report: r }) {
  const runwayTone = r.runway_months !== null && r.runway_months < 9 ? 'blush' : undefined
  return (
    <StatGrid>
      <Stat label="ARR" value={money(r.arr_usd)} sub={`yıllık büyüme ${pct(r.annualized_growth_pct, 0)}`} />
      <Stat
        label="Net yakım / ay"
        value={r.is_cash_flow_positive ? 'Pozitif' : money(r.net_burn_usd)}
        sub={`brüt ${money(r.gross_burn_usd)}`}
        tone={r.is_cash_flow_positive ? 'sage' : undefined}
      />
      <Stat
        label="Runway"
        value={months(r.runway_months)}
        sub={`yatırım sonrası ${months(r.post_investment_runway_months)}`}
        tone={runwayTone}
      />
      <Stat
        label="LTV / CAC"
        value={mult(r.ltv_cac_ratio)}
        sub={`${money(r.ltv_usd)} / ${money(r.cac_usd)}`}
        tone={r.ltv_cac_ratio >= 3 ? 'sage' : 'peach'}
      />
      <Stat
        label="CAC geri dönüş"
        value={r.cac_payback_months !== null ? `${r.cac_payback_months} ay` : '—'}
        sub="hedef < 18 ay"
        tone={r.cac_payback_months !== null && r.cac_payback_months > 18 ? 'peach' : undefined}
      />
      <Stat
        label="Burn multiple"
        value={mult(r.burn_multiple)}
        sub="net yakım / yeni MRR"
        tone={r.burn_multiple !== null && r.burn_multiple > 2.5 ? 'peach' : undefined}
      />
    </StatGrid>
  )
}

export function FlagList({ flags }) {
  if (!flags?.length) return <p className="px-3 py-2 text-muted">Sinyal yok.</p>
  return (
    <ul className="divide-y divide-line">
      {flags.map((flag) => {
        const i = flag.indexOf(':')
        const key = i > 0 ? flag.slice(0, i) : 'Not'
        const text = i > 0 ? flag.slice(i + 1).trim() : flag
        const tone = /^(SAĞLIKLI|DOĞAL|GÜÇLÜ)/.test(key) ? 'sage' : /^KRİTİK/.test(key) ? 'blush' : 'peach'
        return (
          <li key={flag} className="flex items-start gap-2.5 px-3 py-2">
            <Tag tone={tone}>{sentenceCase(key)}</Tag>
            <span className="leading-snug text-ink-2">{text}</span>
          </li>
        )
      })}
    </ul>
  )
}

function ChartTip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-md border border-line bg-panel px-2.5 py-2 text-[11.5px] shadow-sm">
      <div className="mb-1 text-muted">Ay {label}</div>
      {SERIES.map((s) => {
        const p = payload.find((x) => x.dataKey === s.key)
        return (
          <div key={s.key} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-ink-2">
              <span className="h-0.5 w-3" style={{ background: s.color }} />
              {s.label}
            </span>
            <span className="num text-ink">{money(p?.value)}</span>
          </div>
        )
      })}
    </div>
  )
}

export default function FinancialCards({ report: r, startup }) {
  if (!r) return null

  const assumptions = startup
    ? `enf. %${startup.tr_inflation_annual_pct} · kur %${startup.usd_try_depreciation_annual_pct} · şok %${startup.revenue_haircut_pct}`
    : null

  return (
    <div className="space-y-3">
      <Panel title="Stres testi" right={assumptions} bodyClass="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="border-b border-line text-left text-[11px] text-muted">
              <th className="px-3 py-2 font-medium">Senaryo</th>
              <th className="px-3 py-2 text-right font-medium">Gelir / ay</th>
              <th className="px-3 py-2 text-right font-medium">Net yakım / ay</th>
              <th className="px-3 py-2 text-right font-medium">Runway</th>
              <th className="px-3 py-2 text-right font-medium">Yatırım sonrası</th>
              <th className="px-3 py-2 text-right font-medium">LTV/CAC</th>
              <th className="px-3 py-2 text-right font-medium">Payback</th>
              <th className="px-3 py-2 font-medium">Risk</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {r.stress_scenarios.map((s) => (
              <tr key={s.scenario_name} title={s.description} className="hover:bg-paper/60">
                <td className="px-3 py-2 text-ink">{s.scenario_name}</td>
                <td className="num px-3 py-2 text-right">{money(s.monthly_revenue_usd)}</td>
                <td className="num px-3 py-2 text-right">
                  {s.monthly_net_burn_usd <= 0 ? 'pozitif' : money(s.monthly_net_burn_usd)}
                </td>
                <td className="num px-3 py-2 text-right">{months(s.runway_months)}</td>
                <td className="num px-3 py-2 text-right">{months(s.post_investment_runway_months)}</td>
                <td className="num px-3 py-2 text-right">{mult(s.ltv_cac_ratio)}</td>
                <td className="num px-3 py-2 text-right">
                  {s.cac_payback_months !== null ? `${s.cac_payback_months} ay` : '—'}
                </td>
                <td className="px-3 py-2">
                  <Tag tone={RISK_TONE[s.survival_risk_level] || 'neutral'}>{s.survival_risk_level}</Tag>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>

      <div className="grid gap-3 lg:grid-cols-[1fr_300px]">
        <Panel
          title="Nakit · 18 ay"
          right={SERIES.map((s) => (
            <span key={s.key} className="flex items-center gap-1.5">
              <span
                className="h-0.5 w-3"
                style={{
                  background: s.dash
                    ? `repeating-linear-gradient(90deg, ${s.color} 0 3px, transparent 3px 5px)`
                    : s.color,
                }}
              />
              {s.label}
            </span>
          ))}
          bodyClass="px-1 pb-2 pt-3"
        >
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={r.cash_projections} margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
                <CartesianGrid stroke="#eee9df" vertical={false} />
                <XAxis
                  dataKey="month"
                  tick={{ fontSize: 11, fill: '#8c877c' }}
                  tickLine={false}
                  axisLine={{ stroke: '#e8e3d9' }}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#8c877c' }}
                  tickLine={false}
                  axisLine={false}
                  width={58}
                  tickFormatter={(v) => money(v)}
                />
                <Tooltip content={<ChartTip />} cursor={{ stroke: '#d4ccbe', strokeDasharray: '3 3' }} />
                {SERIES.map((s) => (
                  <Line
                    key={s.key}
                    type="monotone"
                    dataKey={s.key}
                    stroke={s.color}
                    strokeWidth={2}
                    strokeDasharray={s.dash}
                    dot={false}
                    activeDot={{ r: 3 }}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel title="Anlaşma & verimlilik" bodyClass="">
          <KV
            rows={[
              ['Post-money', money(r.post_money_valuation_usd)],
              ['Seyrelme', pct(r.dilution_pct, 2)],
              ['ARR çarpanı', mult(r.implied_arr_multiple, 1)],
              ['Hibe / talep', pct(r.non_dilutive_grant_ratio_pct, 1)],
              ['Yıllık büyüme', pct(r.annualized_growth_pct, 0)],
              ['EBITDA marjı', pct(r.ebitda_margin_pct, 1)],
              ['Rule of 40', r.rule_of_40_score !== null ? r.rule_of_40_score.toFixed(1) : '—'],
              ['Reel TL çarpanı', mult(r.real_try_cost_multiplier, 3)],
              ['Makro maliyet baskısı', `+%${r.macro_fx_pressure_pct.toFixed(1)}`, r.macro_fx_pressure_pct > 10 ? 'blush' : undefined],
              ['Finans skoru', `${r.deterministic_score} / 100`],
            ]}
          />
        </Panel>
      </div>
    </div>
  )
}
