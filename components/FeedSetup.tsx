'use client'

import { useState, useRef } from 'react'
import { Link2, Play, Square, RefreshCw, ChevronDown, ChevronRight, Plus, Trash2, Clock } from 'lucide-react'
import DevToolsGuide from './DevToolsGuide'
import type { FeedConfig } from '@/types'

interface Props {
  config: FeedConfig
  status: 'idle' | 'connecting' | 'connected' | 'error'
  onStart: (config: FeedConfig) => void
  onStop: () => void
  recentUrls?: string[]
}

const POLL_OPTIONS = [
  { value: 10,  label: '10s' },
  { value: 30,  label: '30s' },
  { value: 60,  label: '1m' },
  { value: 120, label: '2m' },
  { value: 300, label: '5m' },
]

export default function FeedSetup({ config, status, onStart, onStop, recentUrls = [] }: Props) {
  const [url, setUrl]                 = useState(config.url)
  const [pollInterval, setPollInterval] = useState(config.pollInterval)
  const [showHeaders, setShowHeaders] = useState(false)
  const [headers, setHeaders]         = useState<Array<{ key: string; value: string }>>(
    Object.entries(config.headers).map(([key, value]) => ({ key, value }))
  )
  const [showRecent, setShowRecent]   = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const isMonitoring = status === 'connected'
  const isConnecting = status === 'connecting'

  function addHeader() { setHeaders(h => [...h, { key: '', value: '' }]) }
  function removeHeader(i: number) { setHeaders(h => h.filter((_, idx) => idx !== i)) }
  function updateHeader(i: number, field: 'key' | 'value', val: string) {
    setHeaders(h => h.map((row, idx) => idx === i ? { ...row, [field]: val } : row))
  }

  function handleStart() {
    if (!url.trim()) return
    const headersObj: Record<string, string> = {}
    headers.forEach(({ key, value }) => { if (key.trim()) headersObj[key.trim()] = value })
    onStart({ url: url.trim(), pollInterval, headers: headersObj, maxRecords: 1000 })
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === 'Enter' && !isMonitoring) handleStart()
  }

  // Status indicator
  const dotClass = {
    idle:       'bg-steel',
    connecting: 'bg-amber-400 animate-pulse',
    connected:  'bg-accent animate-pulse-slow',
    error:      'bg-red-400',
  }[status]

  return (
    <div className="space-y-3">
      {/* URL input row */}
      <div
        className="flex items-center gap-2 rounded-[8px] border border-border bg-card p-2 shadow-card transition-all focus-within:border-accent/40 focus-within:shadow-emerald"
      >
        {/* Status dot */}
        <div className="flex items-center gap-2 pl-1.5">
          <span className={`h-2 w-2 shrink-0 rounded-full ${dotClass}`} />
          <Link2 className="h-4 w-4 shrink-0 text-steel" />
        </div>

        {/* URL field */}
        <div className="relative flex-1">
          <input
            ref={inputRef}
            type="url"
            value={url}
            onChange={e => setUrl(e.target.value)}
            onKeyDown={handleKeyDown}
            onFocus={() => recentUrls.length > 0 && setShowRecent(true)}
            onBlur={() => setTimeout(() => setShowRecent(false), 200)}
            placeholder="https://api.example.com/v1/activity/feed"
            disabled={isMonitoring}
            className="w-full bg-transparent font-mono text-xs text-snow placeholder-steel outline-none disabled:opacity-50"
          />

          {showRecent && recentUrls.length > 0 && (
            <div className="card absolute left-0 top-full z-20 mt-1.5 w-full shadow-lift">
              <p className="px-3 pt-2 text-[9px] font-semibold uppercase tracking-widest text-steel">Recent</p>
              {recentUrls.slice(0, 6).map(u => (
                <button
                  key={u}
                  onMouseDown={() => { setUrl(u); setShowRecent(false) }}
                  className="flex w-full items-center gap-2 px-3 py-2 text-left text-[11px] text-steel transition-colors hover:bg-card-hover hover:text-parch"
                >
                  <Clock className="h-3 w-3 shrink-0" />
                  <span className="truncate font-mono">{u}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Poll interval */}
        <div className="flex items-center gap-1 border-l border-border pl-2.5">
          {POLL_OPTIONS.map(opt => (
            <button
              key={opt.value}
              onClick={() => setPollInterval(opt.value)}
              disabled={isMonitoring}
              className={`rounded-[4px] px-2 py-1 text-[11px] font-medium transition-all disabled:opacity-40 ${
                pollInterval === opt.value
                  ? 'bg-accent/15 text-accent'
                  : 'text-steel hover:text-parch'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        {/* Start / Stop */}
        {isMonitoring ? (
          <button
            onClick={onStop}
            className="flex items-center gap-1.5 rounded-[6px] border border-red-500/30 bg-red-500/10 px-4 py-2 text-xs font-semibold text-red-400 transition-all hover:border-red-500/50 hover:bg-red-500/15"
          >
            <Square className="h-3.5 w-3.5" />
            Stop
          </button>
        ) : (
          <button
            onClick={handleStart}
            disabled={!url.trim() || isConnecting}
            className="btn-primary flex items-center gap-1.5 rounded-[6px] px-4 py-2 text-xs"
          >
            {isConnecting
              ? <RefreshCw className="h-3.5 w-3.5 animate-spin" />
              : <Play className="h-3.5 w-3.5" />
            }
            {isConnecting ? 'Connecting…' : 'Monitor'}
          </button>
        )}
      </div>

      {/* Custom headers */}
      <div>
        <button
          onClick={() => setShowHeaders(h => !h)}
          className="flex items-center gap-1.5 text-[11px] text-steel transition-colors hover:text-parch"
        >
          {showHeaders ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          Custom request headers
          {Object.keys(config.headers).length > 0 && (
            <span className="rounded-full border border-accent/25 bg-accent/8 px-1.5 text-[9px] text-accent">
              {Object.keys(config.headers).length}
            </span>
          )}
        </button>

        {showHeaders && (
          <div className="mt-2 space-y-2 rounded-[8px] border border-border bg-surface p-3">
            {headers.map((row, i) => (
              <div key={i} className="flex items-center gap-2">
                <input
                  value={row.key}
                  onChange={e => updateHeader(i, 'key', e.target.value)}
                  placeholder="Header name"
                  className="flex-1 rounded-[6px] border border-border bg-bg px-2.5 py-1.5 font-mono text-[11px] text-snow placeholder-steel outline-none focus:border-accent/40"
                />
                <input
                  value={row.value}
                  onChange={e => updateHeader(i, 'value', e.target.value)}
                  placeholder="Value"
                  className="flex-1 rounded-[6px] border border-border bg-bg px-2.5 py-1.5 font-mono text-[11px] text-snow placeholder-steel outline-none focus:border-accent/40"
                />
                <button
                  onClick={() => removeHeader(i)}
                  className="rounded-[4px] p-1 text-steel transition-colors hover:text-red-400"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
            <button
              onClick={addHeader}
              className="flex items-center gap-1.5 text-[11px] text-steel transition-colors hover:text-accent"
            >
              <Plus className="h-3.5 w-3.5" />
              Add header
            </button>
          </div>
        )}
      </div>

      {/* DevTools guide */}
      <DevToolsGuide />
    </div>
  )
}
