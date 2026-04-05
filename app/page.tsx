'use client'

import { useState, useEffect, useRef, useCallback } from 'react'
import Header from '@/components/Header'
import FeedSetup from '@/components/FeedSetup'
import LiveMonitor from '@/components/LiveMonitor'
import AIInsights from '@/components/AIInsights'
import MLTemplates from '@/components/MLTemplates'
import ScriptOutput from '@/components/ScriptOutput'
import { getApiKeys, getRecentUrls, addRecentUrl, getSessionRecords, saveSessionRecords } from '@/lib/session'
import type { AppState, FeedConfig, FeedRecord, TemplateType } from '@/types'

const DEFAULT_CONFIG: FeedConfig = {
  url: '', pollInterval: 30, headers: {}, maxRecords: 1000,
}

const INITIAL_STATE: AppState = {
  feedConfig: DEFAULT_CONFIG,
  status: 'idle',
  records: [],
  analysis: null,
  isAnalyzing: false,
  selectedTemplate: null,
  generatedScript: null,
  isGenerating: false,
  error: null,
  viewMode: 'table',
}

function extractRecords(data: unknown): unknown[] {
  if (Array.isArray(data)) return data
  if (data && typeof data === 'object') {
    const obj = data as Record<string, unknown>
    for (const key of ['items','data','results','records','entries','events','list','trades','orders']) {
      if (Array.isArray(obj[key])) return obj[key] as unknown[]
    }
    const arrVals = Object.values(obj).filter(Array.isArray)
    if (arrVals.length > 0) return arrVals[0] as unknown[]
    return [data]
  }
  return []
}

function dedupe(existing: FeedRecord[], incoming: FeedRecord[]): FeedRecord[] {
  const seen = new Set(existing.map(r => r._id))
  return [...existing, ...incoming.filter(r => !seen.has(r._id))].slice(-1000)
}

export default function Home() {
  const [state, setState]           = useState<AppState>(INITIAL_STATE)
  const [lastUpdated, setLastUpdated] = useState<number | null>(null)
  const [recentUrls, setRecentUrls] = useState<string[]>([])
  const pollRef = useRef<NodeJS.Timeout | null>(null)
  const analysisTriggered = useRef(false)

  useEffect(() => { setRecentUrls(getRecentUrls()) }, [])
  useEffect(() => () => { if (pollRef.current) clearInterval(pollRef.current) }, [])

  const fetchFeed = useCallback(async (config: FeedConfig): Promise<FeedRecord[]> => {
    const res = await fetch('/api/proxy', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: config.url, headers: config.headers }),
    })
    const result = await res.json()
    if (result.error) throw new Error(result.error)
    if (!result.isJson) throw new Error(`Non-JSON response (${result.contentType})`)
    const ts = Date.now()
    return extractRecords(result.data)
      .filter(r => r !== null && typeof r === 'object')
      .map(r => ({
        ...(r as Record<string, unknown>),
        _id: JSON.stringify(r),
        _collected_at: ts,
      })) as FeedRecord[]
  }, [])

  const analyzeData = useCallback(async (records: FeedRecord[]) => {
    if (analysisTriggered.current) return
    analysisTriggered.current = true
    setState(s => ({ ...s, isAnalyzing: true }))
    try {
      const { groq } = getApiKeys()
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ records: records.slice(0, 20), apiKey: groq || undefined }),
      })
      const result = await res.json()
      if (result.analysis) setState(s => ({ ...s, analysis: result.analysis, isAnalyzing: false }))
      else setState(s => ({ ...s, isAnalyzing: false }))
    } catch {
      setState(s => ({ ...s, isAnalyzing: false }))
    }
  }, [])

  const startMonitoring = useCallback(async (config: FeedConfig) => {
    if (pollRef.current) clearInterval(pollRef.current)
    analysisTriggered.current = false
    setState(s => ({ ...s, feedConfig: config, status: 'connecting', error: null, records: [], analysis: null, selectedTemplate: null, generatedScript: null }))

    const cached = getSessionRecords(config.url)
    if (cached.length > 0) setState(s => ({ ...s, records: cached }))

    addRecentUrl(config.url)
    setRecentUrls(getRecentUrls())

    try {
      const records = await fetchFeed(config)
      setState(s => {
        const merged = dedupe(cached, records)
        saveSessionRecords(config.url, merged)
        return { ...s, status: 'connected', records: merged }
      })
      setLastUpdated(Date.now())
      if (records.length > 0) analyzeData(records)
    } catch (err) {
      setState(s => ({ ...s, status: 'error', error: err instanceof Error ? err.message : 'Connection failed' }))
      return
    }

    pollRef.current = setInterval(async () => {
      try {
        const records = await fetchFeed(config)
        setState(s => {
          const merged = dedupe(s.records, records)
          saveSessionRecords(config.url, merged)
          if (merged.length >= s.records.length + 10 && !s.isAnalyzing) {
            analysisTriggered.current = false
            analyzeData(merged)
          }
          return { ...s, records: merged }
        })
        setLastUpdated(Date.now())
      } catch { /* continue on transient errors */ }
    }, config.pollInterval * 1000)
  }, [fetchFeed, analyzeData])

  const stopMonitoring = useCallback(() => {
    if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null }
    setState(s => ({ ...s, status: 'idle' }))
  }, [])

  const generateScript = useCallback(async (template: TemplateType) => {
    setState(s => ({ ...s, selectedTemplate: template, isGenerating: true }))
    try {
      const res = await fetch('/api/generate-script', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ template, feedUrl: state.feedConfig.url, analysis: state.analysis }),
      })
      const result = await res.json()
      if (result.code) {
        setState(s => ({ ...s, generatedScript: { template, code: result.code, filename: result.filename }, isGenerating: false }))
        setTimeout(() => document.getElementById('script-output')?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100)
      } else {
        setState(s => ({ ...s, isGenerating: false, error: result.error ?? 'Generation failed' }))
      }
    } catch (err) {
      setState(s => ({ ...s, isGenerating: false, error: err instanceof Error ? err.message : 'Generation failed' }))
    }
  }, [state.feedConfig.url, state.analysis])

  const isActive = state.status === 'connected' || state.status === 'connecting'
  const hasData  = state.records.length > 0

  return (
    <div className="flex min-h-screen flex-col">
      <Header />

      <main className="flex-1">

        {/* ── Hero ─────────────────────────────────────────── */}
        <section className="relative overflow-hidden border-b border-border">
          <div className="absolute inset-0 bg-grid-warm opacity-100" />
          {/* Subtle emerald ambient */}
          <div className="pointer-events-none absolute -left-40 top-0 h-72 w-72 rounded-full bg-accent/6 blur-3xl" />
          <div className="pointer-events-none absolute -right-20 top-12 h-48 w-48 rounded-full bg-accent/4 blur-3xl" />

          <div className="relative mx-auto max-w-7xl px-4 py-14 sm:px-6 lg:px-8">

            {/* Tag */}
            <div className="mb-5 flex justify-center sm:justify-start">
              <span className="inline-flex items-center gap-2 rounded-full border border-accent/25 bg-accent/8 px-3 py-1 font-mono text-[10px] font-semibold uppercase tracking-widest text-accent">
                <span className="status-live" />
                ML · Activity Monitor
              </span>
            </div>

            <h1 className="text-center font-heading sm:text-left">
              <span className="block text-snow">Monitor any feed.</span>
              <span className="gradient-text block">Deploy ML anywhere.</span>
            </h1>

            <p className="mt-4 max-w-lg text-center text-sm leading-relaxed text-steel sm:text-left">
              Paste an endpoint from any live activity feed — polymarket, crypto platforms, gig work dashboards,
              X contests, trading signals. The AI layer detects your data structure automatically and generates
              a production-ready Python script for deeper analysis.
            </p>

            {/* Use case chips */}
            <div className="mt-5 flex flex-wrap gap-2">
              {[
                '📈 Polymarket',
                '₿ Crypto Activity',
                '🎯 X Contest Wins',
                '💼 Gig Work Surveys',
                '📊 Trading Signals',
                '🎰 Raffle Analysis',
              ].map(uc => (
                <span key={uc} className="rounded-full border border-border bg-surface px-3 py-1 text-[10px] font-medium text-steel">
                  {uc}
                </span>
              ))}
            </div>
          </div>
        </section>

        {/* ── Main content ─────────────────────────────────── */}
        <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
          <div className="space-y-10">

            {/* Step 1 */}
            <section>
              <Step n={1} label="Connect your activity feed" />
              <div className="mt-4">
                <FeedSetup
                  config={state.feedConfig}
                  status={state.status}
                  onStart={startMonitoring}
                  onStop={stopMonitoring}
                  recentUrls={recentUrls}
                />
              </div>
              {state.error && (
                <div className="mt-3 rounded-[6px] border border-red-500/25 bg-red-500/8 px-4 py-2.5 font-mono text-[11px] text-red-400">
                  <strong>Error: </strong>{state.error}
                </div>
              )}
            </section>

            {/* Step 2: Live data + AI insights */}
            {(isActive || hasData) && (
              <section className="animate-slide-up">
                <Step n={2} label="Live data stream" />
                <div className="mt-4 grid gap-4 xl:grid-cols-3">
                  <div className="xl:col-span-2">
                    <LiveMonitor
                      records={state.records}
                      analysis={state.analysis}
                      lastUpdated={lastUpdated}
                      pollInterval={state.feedConfig.pollInterval}
                    />
                  </div>
                  <div>
                    <AIInsights
                      analysis={state.analysis}
                      isAnalyzing={state.isAnalyzing}
                      onSelectTemplate={generateScript}
                    />
                  </div>
                </div>
              </section>
            )}

            {/* Step 3: ML templates */}
            {hasData && (
              <section className="animate-slide-up">
                <Step n={3} label="Generate ML analysis script" />
                <div className="mt-4">
                  <MLTemplates
                    selected={state.selectedTemplate}
                    isGenerating={state.isGenerating}
                    analysis={state.analysis}
                    onSelect={generateScript}
                  />
                </div>
              </section>
            )}

            {/* Script output */}
            {state.generatedScript && (
              <section id="script-output" className="animate-slide-up">
                <ScriptOutput
                  script={state.generatedScript}
                  onClose={() => setState(s => ({ ...s, generatedScript: null, selectedTemplate: null }))}
                />
              </section>
            )}

            {/* Empty state */}
            {!isActive && !hasData && (
              <div className="flex flex-col items-center py-20 text-center">
                <div className="mb-6 flex items-center gap-3 opacity-30">
                  {['🔴 Anomaly', '💬 Sentiment', '📈 Forecast'].map((t, i) => (
                    <div key={i} className="flex h-16 w-28 items-center justify-center rounded-[8px] border border-border bg-card text-[11px] font-medium text-steel">
                      {t}
                    </div>
                  ))}
                </div>
                <p className="font-heading text-sm font-semibold text-parch">
                  Paste a feed URL above to get started
                </p>
                <p className="mt-2 max-w-sm text-[11px] leading-relaxed text-steel">
                  The app polls your URL, reads the JSON structure with AI, and generates
                  a custom ML script — anomaly detection, sentiment, or time series forecasting.
                </p>
              </div>
            )}

          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-border py-5">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col items-center justify-between gap-2 sm:flex-row">
            <p className="font-mono text-[10px] text-steel">
              RaffleML — Next.js · Groq · scikit-learn · HuggingFace
            </p>
            <div className="flex items-center gap-4 font-mono text-[10px] text-steel">
              <span>Keys stored locally · zero server tracking</span>
              <a href="https://github.com/genjess/raffleml" target="_blank" rel="noopener noreferrer"
                className="transition-colors hover:text-accent">
                GitHub ↗
              </a>
            </div>
          </div>
        </div>
      </footer>
    </div>
  )
}

function Step({ n, label }: { n: number; label: string }) {
  return (
    <div className="flex items-center gap-3">
      <span className="flex h-6 w-6 items-center justify-center rounded-full border border-accent/30 bg-accent/10 font-mono text-[10px] font-bold text-accent">
        {n}
      </span>
      <h2 className="font-heading text-sm font-semibold text-snow tracking-snug">{label}</h2>
      <span className="h-px flex-1 bg-border" />
    </div>
  )
}
