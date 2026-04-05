'use client'

import { AlertTriangle, MessageSquare, TrendingUp, Loader2, ArrowRight } from 'lucide-react'
import type { TemplateType, AIAnalysis } from '@/types'

interface TemplateCard {
  id: TemplateType
  icon: React.ComponentType<{ className?: string }>
  color: string
  activeBorder: string
  title: string
  tag: string
  description: string
  useCases: string[]
  models: string[]
}

const TEMPLATES: TemplateCard[] = [
  {
    id: 'anomaly',
    icon: AlertTriangle,
    color: 'text-red-400',
    activeBorder: 'border-red-400/50',
    title: 'Anomaly Detection',
    tag: 'Isolation Forest',
    description: 'Detect unusual spikes, drops, and outliers in numerical activity streams using statistical + ML methods.',
    useCases: ['Crypto deposits & withdrawals', 'Trading activity spikes', 'Polymarket odds jumps', 'Platform abuse signals'],
    models: ['Isolation Forest', 'Z-score baseline', 'Rolling statistics'],
  },
  {
    id: 'sentiment',
    icon: MessageSquare,
    color: 'text-amber-400',
    activeBorder: 'border-amber-400/50',
    title: 'Sentiment Analysis',
    tag: 'HuggingFace',
    description: 'Analyze text fields for sentiment, extract top keywords, track engagement patterns, and optimize content.',
    useCases: ['X/Twitter contest wins', 'Gig work survey scoring', 'Community health monitoring', 'Review analysis'],
    models: ['twitter-roberta-base', 'VADER fallback', 'Keyword frequency'],
  },
  {
    id: 'timeseries',
    icon: TrendingUp,
    color: 'text-accent',
    activeBorder: 'border-accent/50',
    title: 'Time Series Forecast',
    tag: 'Prophet / ARIMA',
    description: 'Forecast future values from historical patterns with trend decomposition and confidence intervals.',
    useCases: ['Polymarket price prediction', 'Survey volume forecasting', 'Trading signal timing', 'Activity trend analysis'],
    models: ['Facebook Prophet', 'ARIMA fallback', 'Trend decomposition'],
  },
]

interface Props {
  selected: TemplateType | null
  isGenerating: boolean
  analysis: AIAnalysis | null
  onSelect: (t: TemplateType) => void
}

export default function MLTemplates({ selected, isGenerating, analysis, onSelect }: Props) {
  const suggested = analysis?.suggestedTemplate

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-snow">Choose an ML Template</h2>
          <p className="mt-0.5 text-[11px] text-steel">
            Generates a complete, runnable Python script — Google Colab or local
          </p>
        </div>
        {suggested && (
          <span className="text-[10px] text-steel">
            AI recommends <span className="font-medium text-accent">{suggested}</span>
          </span>
        )}
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        {TEMPLATES.map(tpl => {
          const isSelected  = selected === tpl.id
          const isSuggested = suggested === tpl.id && !selected
          const isLoading   = isGenerating && isSelected

          return (
            <button
              key={tpl.id}
              onClick={() => onSelect(tpl.id)}
              disabled={isGenerating}
              className={`relative flex flex-col rounded-[8px] border bg-card p-4 text-left shadow-card transition-all duration-200 hover:bg-card-hover disabled:cursor-not-allowed ${
                isSelected
                  ? `${tpl.activeBorder} shadow-emerald`
                  : 'border-border hover:border-charcoal'
              }`}
            >
              {isSuggested && (
                <span className="absolute right-3 top-3 rounded-full border border-accent/30 bg-accent/10 px-2 py-0.5 text-[9px] font-bold uppercase tracking-widest text-accent">
                  Suggested
                </span>
              )}

              {/* Icon */}
              <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-[6px] border border-border bg-surface">
                {isLoading
                  ? <Loader2 className={`h-5 w-5 animate-spin ${tpl.color}`} />
                  : <tpl.icon className={`h-5 w-5 ${tpl.color}`} />
                }
              </div>

              {/* Title + tag */}
              <p className="font-heading text-sm font-semibold text-snow">{tpl.title}</p>
              <p className={`mt-0.5 font-mono text-[10px] ${tpl.color}`}>{tpl.tag}</p>

              {/* Description */}
              <p className="mt-2 text-[11px] leading-relaxed text-steel">{tpl.description}</p>

              {/* Use cases */}
              <ul className="mt-3 space-y-1">
                {tpl.useCases.map(uc => (
                  <li key={uc} className="flex items-center gap-1.5 text-[10px] text-steel">
                    <span className={`h-1 w-1 shrink-0 rounded-full bg-current ${tpl.color}`} />
                    {uc}
                  </li>
                ))}
              </ul>

              {/* Model tags */}
              <div className="mt-3 flex flex-wrap gap-1">
                {tpl.models.map(m => (
                  <span
                    key={m}
                    className="rounded-[3px] border border-border bg-surface px-1.5 py-0.5 font-mono text-[9px] text-steel"
                  >
                    {m}
                  </span>
                ))}
              </div>

              {/* CTA */}
              <div className={`mt-4 flex items-center gap-1.5 text-[11px] font-semibold transition-colors ${
                isSelected ? tpl.color : 'text-steel'
              }`}>
                {isLoading ? (
                  <><Loader2 className="h-3.5 w-3.5 animate-spin" /> Generating…</>
                ) : isSelected ? (
                  <>Script ready ↓</>
                ) : (
                  <>Generate script <ArrowRight className="h-3.5 w-3.5" /></>
                )}
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}
