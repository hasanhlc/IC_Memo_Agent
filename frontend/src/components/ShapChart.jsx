import React from 'react'
import { Panel, Stat, StatGrid, Tag } from './ui'
import { pct, scoreTone } from '../lib/format'

export default function ShapChart({ mlPrediction: ml }) {
  if (!ml) return null

  const rows = ml.shap_contributions
  const maxAbs = Math.max(...rows.map((c) => Math.abs(c.shap_value)), 0.0001)
  const tone = scoreTone(ml.investability_score_pct)
  const band = ml.risk_band.replace(/\s*\(.*\)$/, '')

  return (
    <div className="space-y-3">
      <StatGrid cols="md:grid-cols-4">
        <Stat label="Model skoru" value={pct(ml.investability_score_pct)} sub={band} tone={tone} />
        <Stat label="ROC-AUC" value={ml.model_roc_auc.toFixed(3)} sub="holdout" />
        <Stat label="Eğitim verisi" value={(ml.training_rows || 0).toLocaleString('tr-TR')} sub="gerçek vaka" />
        <Stat label="Base value" value={ml.base_value.toFixed(3)} sub="log-odds" />
      </StatGrid>

      <Panel
        title="SHAP katkıları"
        right={<span className="truncate">{ml.dataset_source}</span>}
        bodyClass="overflow-x-auto"
      >
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="border-b border-line text-left text-[11px] text-muted">
              <th className="px-3 py-2 font-medium">Özellik</th>
              <th className="px-3 py-2 text-right font-medium">Değer</th>
              <th className="w-[38%] px-3 py-2 font-medium">
                <div className="flex justify-between">
                  <span>düşürür</span>
                  <span>artırır</span>
                </div>
              </th>
              <th className="px-3 py-2 text-right font-medium">SHAP</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {rows.map((c) => {
              const pos = c.shap_value >= 0
              const w = (Math.abs(c.shap_value) / maxAbs) * 50
              return (
                <tr key={c.feature} className="hover:bg-paper/60">
                  <td className="px-3 py-1.5 text-ink-2">{c.label}</td>
                  <td className="num px-3 py-1.5 text-right text-muted">{c.feature_value}</td>
                  <td className="px-3 py-1.5">
                    <div className="relative h-3">
                      <div className="absolute inset-y-[-3px] left-1/2 w-px bg-line-strong" />
                      <div
                        className={`absolute inset-y-0 rounded-sm ${pos ? 'bg-sage-300' : 'bg-blush-300'}`}
                        style={pos ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }}
                      />
                    </div>
                  </td>
                  <td className={`num px-3 py-1.5 text-right ${pos ? 'text-sage-700' : 'text-blush-700'}`}>
                    {pos ? '+' : ''}
                    {c.shap_value.toFixed(3)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </Panel>

      <div className="flex items-center gap-2 text-[11.5px] text-muted">
        <Tag tone={tone}>{band}</Tag>
        <span>Skor, finansal metriklerden bağımsız olarak geçmiş exit verisine benzerliği ölçer.</span>
      </div>
    </div>
  )
}
