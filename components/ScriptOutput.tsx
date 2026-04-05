'use client'

import { useState } from 'react'
import { Copy, CheckCircle, Download, ExternalLink, Terminal, X } from 'lucide-react'
import type { GeneratedScript } from '@/types'

interface Props {
  script: GeneratedScript
  onClose?: () => void
}

const TEMPLATE_LABELS = {
  anomaly:    'Anomaly Detection',
  sentiment:  'Sentiment Analysis',
  timeseries: 'Time Series Forecast',
}

const TEMPLATE_COLOR = {
  anomaly:    'text-red-400',
  sentiment:  'text-amber-400',
  timeseries: 'text-accent',
}

function HighlightedCode({ code }: { code: string }) {
  const lines = code.split('\n')

  function tokenize(line: string): React.ReactNode {
    if (line.trimStart().startsWith('#')) {
      return <span className="text-steel italic">{line}</span>
    }
    const kws = /\b(import|from|as|def|class|if|else|elif|for|in|while|try|except|return|True|False|None|and|or|not|with|is|lambda|yield|raise|pass|break|continue)\b/g
    const strs = /("""[\s\S]*?"""|'''[\s\S]*?'''|"[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*')/g
    const nums = /\b(\d+\.?\d*)\b/g
    const builtins = /\b(print|len|range|list|dict|str|int|float|bool|type|isinstance|enumerate|zip|map|sorted|set|any|all|max|min|sum)\b/g

    // Replace markers
    let s = line
    s = s.replace(kws, m => `‹KW›${m}‹/KW›`)
    s = s.replace(strs, m => `‹STR›${m}‹/STR›`)
    s = s.replace(nums, m => `‹NUM›${m}‹/NUM›`)
    s = s.replace(builtins, m => `‹BI›${m}‹/BI›`)

    const parts = s.split(/(‹KW›|‹\/KW›|‹STR›|‹\/STR›|‹NUM›|‹\/NUM›|‹BI›|‹\/BI›)/)
    const nodes: React.ReactNode[] = []
    let type = 'default'
    for (const p of parts) {
      if (p === '‹KW›')  { type = 'kw';  continue }
      if (p === '‹/KW›') { type = 'def'; continue }
      if (p === '‹STR›') { type = 'str'; continue }
      if (p === '‹/STR›'){ type = 'def'; continue }
      if (p === '‹NUM›') { type = 'num'; continue }
      if (p === '‹/NUM›'){ type = 'def'; continue }
      if (p === '‹BI›')  { type = 'bi';  continue }
      if (p === '‹/BI›') { type = 'def'; continue }
      if (!p) continue
      const cls =
        type === 'kw'  ? 'text-accent' :
        type === 'str' ? 'text-emerald-400/80' :
        type === 'num' ? 'text-amber-400' :
        type === 'bi'  ? 'text-[#2fd6a1]' :
        'text-parch'
      nodes.push(<span key={nodes.length} className={cls}>{p}</span>)
    }
    return <>{nodes}</>
  }

  return (
    <div className="overflow-x-auto">
      <pre className="min-w-max p-4 font-mono text-[11px] leading-5">
        {lines.map((line, i) => (
          <div key={i} className="flex">
            <span className="mr-4 min-w-[2.5rem] select-none text-right font-mono text-[9px] text-steel/40">
              {i + 1}
            </span>
            <span>{tokenize(line)}</span>
          </div>
        ))}
      </pre>
    </div>
  )
}

export default function ScriptOutput({ script, onClose }: Props) {
  const [copied, setCopied] = useState(false)
  const lines = script.code.split('\n').length

  function copyCode() {
    navigator.clipboard.writeText(script.code).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 2500)
    })
  }

  function downloadPy() {
    const blob = new Blob([script.code], { type: 'text/x-python' })
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: script.filename })
    a.click()
    URL.revokeObjectURL(a.href)
  }

  function downloadIpynb() {
    const nb = {
      nbformat: 4, nbformat_minor: 5,
      metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
      cells: [
        { cell_type: 'markdown', metadata: {}, source: [`# RaffleML — ${TEMPLATE_LABELS[script.template]}`] },
        { cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: script.code.split('\n').map((l, i, a) => i < a.length - 1 ? l + '\n' : l) },
      ],
    }
    const a = Object.assign(document.createElement('a'), {
      href: URL.createObjectURL(new Blob([JSON.stringify(nb, null, 2)], { type: 'application/json' })),
      download: script.filename.replace('.py', '.ipynb'),
    })
    a.click(); URL.revokeObjectURL(a.href)
  }

  return (
    <div className="card overflow-hidden animate-slide-up">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-[6px] border border-accent/25 bg-accent/8">
            <Terminal className="h-4 w-4 text-accent" />
          </div>
          <div>
            <p className="text-xs font-semibold text-snow">
              Generated Script
              <span className={`ml-2 font-mono text-[11px] ${TEMPLATE_COLOR[script.template]}`}>
                {TEMPLATE_LABELS[script.template]}
              </span>
            </p>
            <p className="font-mono text-[10px] text-steel">{script.filename} · {lines} lines</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={copyCode}
            className={`flex items-center gap-1.5 rounded-[6px] border px-3 py-1.5 text-[11px] font-semibold transition-all ${
              copied
                ? 'border-accent/40 bg-accent/10 text-accent'
                : 'btn-ghost'
            }`}
          >
            {copied ? <CheckCircle className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? 'Copied!' : 'Copy'}
          </button>

          <button
            onClick={downloadPy}
            className="btn-ghost flex items-center gap-1.5 rounded-[6px] border border-border px-3 py-1.5 text-[11px] font-semibold"
          >
            <Download className="h-3.5 w-3.5" />
            .py
          </button>

          <button
            onClick={downloadIpynb}
            className="flex items-center gap-1.5 rounded-[6px] border border-accent/30 bg-accent/8 px-3 py-1.5 text-[11px] font-semibold text-accent transition-all hover:bg-accent/15"
          >
            <Download className="h-3.5 w-3.5" />
            .ipynb
          </button>

          <a
            href="https://colab.research.google.com/#create=true"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 rounded-[6px] border border-[#F9AB00]/30 bg-[#F9AB00]/8 px-3 py-1.5 text-[11px] font-semibold text-[#F9AB00] transition-all hover:bg-[#F9AB00]/15"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            Open Colab
          </a>

          {onClose && (
            <button
              onClick={onClose}
              className="rounded-[6px] p-1.5 text-steel transition-colors hover:text-parch"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {/* Colab tip */}
      <div className="border-b border-border bg-[#F9AB00]/5 px-5 py-2">
        <p className="text-[10px] text-[#F9AB00]/70">
          <strong className="text-[#F9AB00]">Colab:</strong> Copy script → Open Colab → New notebook → paste.
          Or download <strong>.ipynb</strong> → Colab File → Upload notebook.
        </p>
      </div>

      {/* Code */}
      <div className="max-h-[540px] overflow-y-auto bg-bg">
        <HighlightedCode code={script.code} />
      </div>
    </div>
  )
}
