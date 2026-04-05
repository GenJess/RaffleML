'use client'

import { useState } from 'react'
import { ChevronDown, ChevronRight, Monitor, Network, Filter, Copy, CheckCircle } from 'lucide-react'

const steps = [
  {
    icon: Monitor,
    title: 'Open DevTools',
    detail: 'Press F12 (Windows/Linux) or Cmd+Option+I (Mac) while on the page you want to monitor.',
  },
  {
    icon: Network,
    title: 'Network tab',
    detail: "Click the Network tab at the top of DevTools. If it's empty, refresh the page.",
  },
  {
    icon: Filter,
    title: 'Filter Fetch / XHR',
    detail: 'Click "Fetch/XHR" in the filter bar — this hides images and CSS, leaving only API calls.',
  },
  {
    icon: Copy,
    title: 'Copy the URL',
    detail: 'Find a request that refreshes often. Right-click → Copy → Copy URL. Paste it above.',
  },
]

interface Props {
  defaultOpen?: boolean
}

export default function DevToolsGuide({ defaultOpen = false }: Props) {
  const [open, setOpen] = useState(defaultOpen)
  const [copied, setCopied] = useState(false)

  const example = 'https://api.example.com/v1/activity/feed'

  function copyExample() {
    navigator.clipboard.writeText(example).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    })
  }

  return (
    <div className="card overflow-hidden">
      <button
        onClick={() => setOpen(o => !o)}
        className="flex w-full items-center justify-between px-4 py-3 text-left transition-colors hover:bg-card-hover"
      >
        <div className="flex items-center gap-2.5">
          <Network className="h-3.5 w-3.5 text-accent" />
          <span className="text-xs font-medium text-snow">How to find your feed URL</span>
          <span className="rounded-full border border-accent/25 bg-accent/8 px-2 py-0.5 text-[9px] font-semibold uppercase tracking-widest text-accent">
            DevTools
          </span>
        </div>
        {open
          ? <ChevronDown className="h-3.5 w-3.5 text-steel" />
          : <ChevronRight className="h-3.5 w-3.5 text-steel" />
        }
      </button>

      {open && (
        <div className="border-t border-border px-4 py-4">
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {steps.map((step, i) => (
              <div key={i} className="flex gap-3 rounded-[6px] border border-border bg-surface p-3">
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] border border-border bg-bg">
                  <step.icon className="h-3.5 w-3.5 text-accent" />
                </div>
                <div>
                  <p className="text-[11px] font-semibold text-snow">
                    <span className="mr-1.5 font-mono text-accent">{i + 1}.</span>
                    {step.title}
                  </p>
                  <p className="mt-1 text-[10px] leading-relaxed text-steel">{step.detail}</p>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-3 rounded-[6px] border border-accent/20 bg-accent/5 p-3">
            <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-widest text-accent">
              Example URL format
            </p>
            <div className="flex items-center gap-2">
              <code className="flex-1 rounded-[4px] border border-border bg-bg px-3 py-2 font-mono text-[11px] text-parch">
                {example}
              </code>
              <button
                onClick={copyExample}
                className="btn-ghost flex items-center gap-1.5 rounded-[6px] px-2.5 py-2 text-[11px]"
              >
                {copied
                  ? <CheckCircle className="h-3.5 w-3.5 text-accent" />
                  : <Copy className="h-3.5 w-3.5" />
                }
              </button>
            </div>
            <p className="mt-1.5 text-[10px] text-steel">
              The URL often contains words like{' '}
              <span className="text-parch">feed</span>,{' '}
              <span className="text-parch">activity</span>,{' '}
              <span className="text-parch">events</span>, or{' '}
              <span className="text-parch">recent</span>.
            </p>
          </div>
        </div>
      )}
    </div>
  )
}
