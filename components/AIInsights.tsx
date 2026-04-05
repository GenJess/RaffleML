'use client'

import { Sparkles, Loader2, Target, Clock, Zap, ChevronRight } from 'lucide-react'
import type { AIAnalysis, TemplateType } from '@/types'

interface Props {
  analysis: AIAnalysis | null
  isAnalyzing: boolean
  onSelectTemplate: (t: TemplateType) => void
}

const TEMPLATE_LABELS: Record<TemplateType, string> = {
  anomaly:    'Anomaly Detection',
  sentiment:  'Sentiment Analysis',
  timeseries: 'Time Series Forecast',
}

const TEMPLATE_TAG_CLASS: Record<TemplateType, string> = {
  anomaly:    'border-red-500/30  bg-red-500/8  text-red-400',
  sentiment:  'border-amber-400/30 bg-amber-400/8 text-amber-400',
  timeseries: 'border-accent/30  bg-accent/8   text-accent',
}

const TYPE_ICON: Record<string, string> = {
  string: '❝', number: '#', timestamp: '⏱', boolean: '⚡', object: '{}', array: '[]',
}

export default function AIInsights({ analysis, isAnalyzing, onSelectTemplate }: Props) {
  if (isAnalyzing) {
    return (
      <div className="card p-5">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-[6px] border border-accent/25 bg-accent/8">
            <Loader2 className="h-4 w-4 animate-spin text-accent" />
          </div>
          <div>
            <p className="text-sm font-semibold text-snow">Analyzing feed…</p>
            <p className="text-[11px] text-steel">AI is reading your data structure</p>
          </div>
        </div>
      </div>
    )
  }

  if (!analysis) return null

  return (
    <div className="card overflow-hidden animate-fade-in">
      {/* Header */}
      <div className="flex items-center gap-2.5 border-b border-border px-4 py-3.5">
        <div className="flex h-8 w-8 items-center justify-center rounded-[6px] border border-accent/25 bg-accent/8">
          <Sparkles className="h-4 w-4 text-accent" />
        </div>
        <div className="flex-1">
          <p className="text-xs font-semibold text-snow">AI Analysis</p>
          <p className="text-[10px] text-steel">{analysis.dataType}</p>
        </div>
      </div>

      <div className="space-y-4 p-4">
        {/* Suggested template */}
        <button
          onClick={() => onSelectTemplate(analysis.suggestedTemplate)}
          className={`flex w-full items-center gap-2 rounded-[6px] border px-3 py-2.5 text-left transition-all hover:opacity-80 ${
            TEMPLATE_TAG_CLASS[analysis.suggestedTemplate]
          }`}
        >
          <Zap className="h-3.5 w-3.5 shrink-0" />
          <div className="flex-1">
            <p className="text-[9px] font-semibold uppercase tracking-widest opacity-70">AI suggests</p>
            <p className="text-xs font-semibold">{TEMPLATE_LABELS[analysis.suggestedTemplate]}</p>
          </div>
          <ChevronRight className="h-3.5 w-3.5 opacity-60" />
        </button>

        {/* Key fields */}
        <div>
          <p className="mb-2 text-[9px] font-semibold uppercase tracking-widest text-steel">Detected Fields</p>
          <div className="flex flex-wrap gap-1.5">
            {analysis.keyFields.slice(0, 12).map(field => (
              <div
                key={field.field}
                className={`inline-flex items-center gap-1 rounded-[4px] border px-2 py-1 text-[10px] font-mono ${
                  field.field === analysis.targetField
                    ? 'border-accent/35 bg-accent/8 text-accent'
                    : field.field === analysis.timestampField
                    ? 'border-amber-400/30 bg-amber-400/8 text-amber-400'
                    : 'border-border bg-surface text-parch'
                }`}
              >
                <span className="opacity-60">{TYPE_ICON[field.type] ?? '·'}</span>
                {field.field}
                {field.field === analysis.targetField && <span className="opacity-50 text-[9px]">target</span>}
                {field.field === analysis.timestampField && <span className="opacity-50 text-[9px]">ts</span>}
              </div>
            ))}
          </div>
        </div>

        {/* Detected columns */}
        {(analysis.targetField || analysis.timestampField) && (
          <div className="grid gap-2 grid-cols-1">
            {analysis.targetField && (
              <div className="flex items-center gap-2 rounded-[6px] border border-accent/20 bg-accent/5 px-3 py-2">
                <Target className="h-3.5 w-3.5 shrink-0 text-accent" />
                <div>
                  <p className="text-[9px] font-semibold uppercase tracking-widest text-accent/60">Target</p>
                  <p className="font-mono text-[11px] text-snow">{analysis.targetField}</p>
                </div>
              </div>
            )}
            {analysis.timestampField && (
              <div className="flex items-center gap-2 rounded-[6px] border border-amber-400/20 bg-amber-400/5 px-3 py-2">
                <Clock className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                <div>
                  <p className="text-[9px] font-semibold uppercase tracking-widest text-amber-400/60">Timestamp</p>
                  <p className="font-mono text-[11px] text-snow">{analysis.timestampField}</p>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Insights */}
        <div>
          <p className="mb-2 text-[9px] font-semibold uppercase tracking-widest text-steel">Insights</p>
          <ul className="space-y-1.5">
            {analysis.insights.map((insight, i) => (
              <li key={i} className="flex items-start gap-2 text-[11px] text-parch">
                <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-accent/50" />
                {insight}
              </li>
            ))}
          </ul>
        </div>

        {/* Use case */}
        <p className="rounded-[6px] border border-border bg-surface px-3 py-2.5 text-[11px] leading-relaxed text-steel">
          {analysis.potentialUseCase}
        </p>
      </div>
    </div>
  )
}
