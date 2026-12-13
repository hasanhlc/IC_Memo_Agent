import React from 'react'
import { Dot } from './ui'

export const PIPELINE_STEPS = [
  { id: 'finance', title: 'Finans' },
  { id: 'ml_shap', title: 'Model' },
  { id: 'tools', title: 'Kaynaklar' },
  { id: 'fin_agent', title: 'Finansal DD' },
  { id: 'tech_agent', title: 'Teknik DD' },
  { id: 'ic_agent', title: 'Memo' },
]

export default function AgentProgressStepper({ stepStates }) {
  return (
    <ol className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[12px]">
      {PIPELINE_STEPS.map((step, i) => {
        const state = stepStates[step.id] || {}
        const status = state.status || 'pending'
        const tone = status === 'done' ? 'sage' : status === 'in_progress' ? 'lav' : 'neutral'
        return (
          <li key={step.id} className="flex items-center gap-2.5" title={state.detail || ''}>
            <span className="flex items-center gap-1.5">
              <span className={status === 'in_progress' ? 'animate-pulse' : ''}>
                <Dot tone={tone} />
              </span>
              <span className={status === 'pending' ? 'text-muted' : 'text-ink-2'}>{step.title}</span>
            </span>
            {i < PIPELINE_STEPS.length - 1 && <span className="h-px w-3 bg-line-strong" />}
          </li>
        )
      })}
    </ol>
  )
}
