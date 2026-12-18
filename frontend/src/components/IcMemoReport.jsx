import React from 'react'
import { Dot, Panel, Stat, StatGrid, Tag } from './ui'
import { money, mult, pct, recommendationMeta, scoreTone } from '../lib/format'

function buildMarkdownReport(data) {
  const {
    startup,
    financial_report: fin,
    vc_returns: vc,
    ml_prediction: ml,
    financial_agent: fa,
    technical_agent: ta,
    ic_memo: m,
  } = data
  const baseExit = vc?.scenarios?.find((s) => s.scenario_key === 'base') || vc?.scenarios?.[1]
  const vcLines = vc
    ? [
        '',
        '## VC Çıkış, Cap Table & Monte Carlo Simülasyonu',
        `- Giriş Payı: %${vc.cap_table.entry_ownership_pct.toFixed(2)} -> Çıkış Payı: %${vc.cap_table.exit_ownership_pct.toFixed(2)} (Gelecek seyrelme: %${vc.cap_table.future_round_dilution_pct.toFixed(1)})`,
        `- Baz Çıkış (${vc.assumptions.exit_horizon_years} Yıl): ${baseExit?.moic?.toFixed(2)}x MOIC · %${baseExit?.irr_pct?.toFixed(1)} IRR · Çıkış Değeri: $${(baseExit?.exit_valuation_usd || 0).toLocaleString('en-US')}`,
        `- Monte Carlo (2.000 Senaryo): Medyan ${vc.monte_carlo.median_moic.toFixed(2)}x MOIC · >=${vc.assumptions.target_moic_hurdle.toFixed(1)}x Olasılığı: %${vc.monte_carlo.prob_target_hurdle_pct.toFixed(1)} · Anapara Kayıp Riski (<1x): %${vc.monte_carlo.prob_loss_pct.toFixed(1)}`,
        `- Değerleme Hükmü: ${vc.valuation_verdict} (${vc.assumptions.target_moic_hurdle.toFixed(1)}x Hedef Tavan Pre-Money: $${vc.max_fair_pre_money_usd.toLocaleString('en-US')})`,
      ]
    : []
  return [
    `# IC Memo — ${startup.company_name}`,
    '',
    `- Karar: ${m.recommendation}`,
    `- IC skoru: ${m.overall_ic_score.toFixed(1)} / 100`,
    `- Model skoru: %${ml.investability_score_pct.toFixed(1)} (${ml.risk_band})`,
    `- TRL: ${ta.validated_trl}/9 (beyan ${startup.trl_claimed}) · IP: ${ta.ip_moat_strength}`,
    `- ${startup.location} · ${startup.stage} · ${startup.sector}`,
    '',
    '## Yönetici özeti',
    m.executive_summary,
    '',
    '## Yatırım tezi',
    ...m.investment_thesis.map((t) => `- ${t}`),
    '',
    '## Finansal özet',
    `- ARR: $${fin.arr_usd.toLocaleString('en-US')}`,
    `- Net yakım / ay: $${fin.net_burn_usd.toLocaleString('en-US')}`,
    `- Runway: ${fin.runway_months ?? '∞'} ay (yatırım sonrası ${fin.post_investment_runway_months ?? '∞'} ay)`,
    `- LTV/CAC: ${fin.ltv_cac_ratio.toFixed(2)}x · Payback: ${fin.cac_payback_months ?? '—'} ay`,
    `- Makro maliyet baskısı: +%${fin.macro_fx_pressure_pct.toFixed(1)}`,
    ...vcLines,
    '',
    `## Finansal DD (${fa.financial_verdict})`,
    `- ${fa.unit_economics_commentary}`,
    `- ${fa.macro_stress_commentary}`,
    `- ${fa.capital_efficiency_assessment}`,
    '',
    '## Teknik DD',
    `- ${ta.trl_gap_analysis}`,
    `- ${ta.academic_corroboration_summary}`,
    '',
    '## Boğa / Ayı',
    `- Boğa: ${m.bull_case}`,
    `- Ayı: ${m.bear_case}`,
    '',
    '## Riskler',
    ...m.key_risks_and_mitigations.map((r) => `- [${r.severity}] ${r.risk} — ${r.mitigation}`),
    '',
    '## Koşullar',
    ...m.ic_conditions_and_milestones.map((c) => `- ${c}`),
    '',
    '## Değerleme',
    m.valuation_and_deal_notes,
  ].join('\n')
}

const SEVERITY_TONE = { Yüksek: 'blush', Orta: 'butter', Düşük: 'sage' }

export function DecisionStrip({ result }) {
  const { ic_memo: m, ml_prediction: ml, financial_report: fin, vc_returns: vc, technical_agent: ta, startup } = result
  const rec = recommendationMeta(m.recommendation)
  const baseExit = vc?.scenarios?.find((s) => s.scenario_key === 'base') || vc?.scenarios?.[1]
  const hurdle = vc?.assumptions?.target_moic_hurdle || 3.0
  return (
    <StatGrid cols={baseExit ? 'md:grid-cols-6' : 'md:grid-cols-5'}>
      <div className="col-span-2 bg-panel px-3 py-2.5 md:col-span-1">
        <div className="text-[11px] text-muted">Karar</div>
        <div className="mt-1.5">
          <Tag tone={rec.tone} className="h-6 px-2 text-[12px]">
            {rec.label}
          </Tag>
        </div>
      </div>
      <Stat label="IC skoru" value={m.overall_ic_score.toFixed(1)} sub="/ 100" tone={scoreTone(m.overall_ic_score)} />
      <Stat
        label="Model skoru"
        value={pct(ml.investability_score_pct)}
        sub={ml.risk_band.replace(/\s*\(.*\)$/, '')}
      />
      <Stat label="Finans skoru" value={fin.deterministic_score.toFixed(1)} sub="/ 100" />
      {baseExit && (
        <Stat
          label="Baz çıkış MOIC"
          value={mult(baseExit.moic)}
          sub={`IRR ${pct(baseExit.irr_pct, 0)} · tavan ${vc.max_fair_pre_money_usd > 0 ? money(vc.max_fair_pre_money_usd) : '—'}`}
          tone={baseExit.moic >= hurdle ? 'sage' : baseExit.moic >= 1.8 ? 'butter' : 'blush'}
        />
      )}
      <Stat label="TRL" value={`${ta.validated_trl}/9`} sub={`beyan ${startup.trl_claimed} · IP ${ta.ip_moat_strength.toLowerCase()}`} />
    </StatGrid>
  )
}

export function SourcesPanel({ result }) {
  const { openalex_report: oa, market_report: mk } = result
  const web = [...mk.market_snippets, ...mk.red_flag_snippets]
  return (
    <div className="grid gap-3 lg:grid-cols-2">
      <Panel
        title="OpenAlex"
        right={
          <>
            <span className="num">{oa.total_works_found.toLocaleString('tr-TR')} yayın</span>
            <Tag tone={oa.status === 'live' ? 'sage' : 'neutral'}>{oa.status === 'live' ? 'canlı' : 'çevrimdışı'}</Tag>
          </>
        }
        bodyClass=""
      >
        {oa.top_papers.length ? (
          <ul className="divide-y divide-line">
            {oa.top_papers.map((p) => (
              <li key={p.url || p.title} className="px-3 py-2">
                <a
                  href={p.url || undefined}
                  target="_blank"
                  rel="noreferrer"
                  className="text-ink hover:text-lav-700 hover:underline"
                >
                  {p.title}
                </a>
                <div className="num mt-0.5 text-[11px] text-muted">
                  {p.publication_year || '—'} · {p.venue || 'kaynak yok'} · {p.cited_by_count} atıf
                </div>
              </li>
            ))}
          </ul>
        ) : (
          <p className="px-3 py-2.5 text-muted">{oa.error_detail || 'Sonuç yok.'}</p>
        )}
        <div className="border-t border-line px-3 py-1.5 font-mono text-[11px] text-muted">{oa.query}</div>
      </Panel>

      <Panel
        title="Web · pazar & risk"
        right={<Tag tone={mk.status === 'live' ? 'sage' : 'neutral'}>{mk.status === 'live' ? 'canlı' : 'çevrimdışı'}</Tag>}
        bodyClass=""
      >
        {web.length ? (
          <ul className="max-h-[420px] divide-y divide-line overflow-y-auto">
            {web.map((s, i) => (
              <li key={`${s.href}-${i}`} className="px-3 py-2">
                <a
                  href={s.href}
                  target="_blank"
                  rel="noreferrer"
                  className="line-clamp-1 text-ink hover:text-lav-700 hover:underline"
                >
                  {s.title}
                </a>
                <p className="mt-0.5 line-clamp-2 text-[11.5px] leading-snug text-muted">{s.body}</p>
              </li>
            ))}
          </ul>
        ) : (
          <p className="px-3 py-2.5 text-muted">{mk.error_detail || 'Sonuç yok.'}</p>
        )}
      </Panel>
    </div>
  )
}

export default function IcMemoReport({ result }) {
  if (!result) return null
  const { startup, ic_memo: m, financial_agent: fa, technical_agent: ta, llm_mode } = result
  const rec = recommendationMeta(m.recommendation)

  const downloadMarkdown = () => {
    const blob = new Blob([buildMarkdownReport(result)], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${startup.company_name.toLowerCase().replace(/[^a-z0-9]+/gi, '_')}_ic_memo.md`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="mx-auto max-w-[920px] space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Tag tone={rec.tone}>{rec.label}</Tag>
        <span className="num text-ink-2">IC {m.overall_ic_score.toFixed(1)} / 100</span>
        <span className="text-muted">· {startup.company_name} · {llm_mode}</span>
        <div className="no-print ml-auto flex gap-1.5">
          <button type="button" className="btn" onClick={downloadMarkdown}>
            Markdown
          </button>
          <button type="button" className="btn" onClick={() => window.print()}>
            Yazdır
          </button>
        </div>
      </div>

      {result.llm_warning && (
        <div className="rounded-md border border-butter-300 bg-butter-100 px-3 py-1.5 text-[11.5px] text-butter-700">
          LLM uyarısı (yerel senteze düşüldü): {result.llm_warning}
        </div>
      )}

      <Panel title="Yönetici özeti">
        <p className="leading-relaxed text-ink-2">{m.executive_summary}</p>
      </Panel>

      <Panel title="Yatırım tezi">
        <ol className="list-decimal space-y-1 pl-4 text-ink-2 marker:text-muted">
          {m.investment_thesis.map((t) => (
            <li key={t} className="pl-1 leading-snug">
              {t}
            </li>
          ))}
        </ol>
      </Panel>

      <div className="grid gap-3 md:grid-cols-2">
        <Panel title={<span className="flex items-center gap-1.5"><Dot tone="sage" />Boğa senaryosu</span>}>
          <p className="leading-relaxed text-ink-2">{m.bull_case}</p>
        </Panel>
        <Panel title={<span className="flex items-center gap-1.5"><Dot tone="blush" />Ayı senaryosu</span>}>
          <p className="leading-relaxed text-ink-2">{m.bear_case}</p>
        </Panel>
      </div>

      <Panel title="Riskler" bodyClass="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="border-b border-line text-left text-[11px] text-muted">
              <th className="px-3 py-2 font-medium">Risk</th>
              <th className="px-3 py-2 font-medium">Önem</th>
              <th className="px-3 py-2 font-medium">Önlem</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line align-top">
            {m.key_risks_and_mitigations.map((r) => (
              <tr key={r.risk}>
                <td className="w-[34%] px-3 py-2 text-ink">{r.risk}</td>
                <td className="px-3 py-2">
                  <Tag tone={SEVERITY_TONE[r.severity] || 'neutral'}>{r.severity}</Tag>
                </td>
                <td className="px-3 py-2 leading-snug text-ink-2">{r.mitigation}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>

      <div className="grid gap-3 md:grid-cols-2">
        <Panel title="Koşullar & kilometre taşları">
          <ul className="space-y-1.5 text-ink-2">
            {m.ic_conditions_and_milestones.map((c) => (
              <li key={c} className="flex gap-2 leading-snug">
                <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-muted" />
                {c}
              </li>
            ))}
          </ul>
        </Panel>
        <Panel title="Değerleme">
          <p className="leading-relaxed text-ink-2">{m.valuation_and_deal_notes}</p>
        </Panel>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        <Panel title="Finansal DD" right={<Tag tone="mist">{fa.financial_verdict}</Tag>}>
          <dl className="space-y-2.5 text-ink-2">
            <div>
              <dt className="text-[11px] text-muted">Birim ekonomisi</dt>
              <dd className="mt-0.5 leading-snug">{fa.unit_economics_commentary}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-muted">Makro stres</dt>
              <dd className="mt-0.5 leading-snug">{fa.macro_stress_commentary}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-muted">Sermaye verimliliği</dt>
              <dd className="mt-0.5 leading-snug">{fa.capital_efficiency_assessment}</dd>
            </div>
          </dl>
        </Panel>
        <Panel
          title="Teknik DD"
          right={
            <>
              <Tag tone="lav">TRL {ta.validated_trl}/9</Tag>
              <Tag>IP {ta.ip_moat_strength}</Tag>
            </>
          }
        >
          <dl className="space-y-2.5 text-ink-2">
            <div>
              <dt className="text-[11px] text-muted">TRL doğrulama</dt>
              <dd className="mt-0.5 leading-snug">{ta.trl_gap_analysis}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-muted">Literatür</dt>
              <dd className="mt-0.5 leading-snug">{ta.academic_corroboration_summary}</dd>
            </div>
            {ta.market_and_red_flags.length > 0 && (
              <div>
                <dt className="text-[11px] text-muted">Pazar & risk sinyalleri</dt>
                <dd className="mt-0.5">
                  <ul className="space-y-1">
                    {ta.market_and_red_flags.map((f) => (
                      <li key={f} className="leading-snug">
                        – {f}
                      </li>
                    ))}
                  </ul>
                </dd>
              </div>
            )}
          </dl>
        </Panel>
      </div>
    </div>
  )
}
