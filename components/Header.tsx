'use client'

import { useState } from 'react'
import { Activity, Key, Github } from 'lucide-react'
import ApiKeyModal from './ApiKeyModal'

export default function Header() {
  const [keysOpen, setKeysOpen] = useState(false)

  return (
    <>
      <header className="sticky top-0 z-50 border-b border-border bg-bg/90 backdrop-blur-md">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex h-14 items-center justify-between">

            {/* Logo */}
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 items-center justify-center rounded-[6px] border border-border bg-surface shadow-card">
                <Activity className="h-4 w-4 text-accent" />
              </div>
              <span className="font-heading text-sm font-semibold tracking-tight text-snow">
                Raffle<span className="text-accent">ML</span>
              </span>
              <span className="hidden rounded-full border border-border bg-surface px-2.5 py-0.5 text-[10px] font-medium uppercase tracking-widest text-steel sm:inline-block">
                Activity Monitor
              </span>
            </div>

            {/* Actions */}
            <div className="flex items-center gap-2">
              <a
                href="https://github.com/genjess/raffleml"
                target="_blank"
                rel="noopener noreferrer"
                className="btn-ghost flex items-center gap-1.5 rounded-[6px] px-3 py-1.5 text-xs"
              >
                <Github className="h-3.5 w-3.5" />
                <span className="hidden sm:block">GitHub</span>
              </a>
              <button
                onClick={() => setKeysOpen(true)}
                className="btn-ghost flex items-center gap-1.5 rounded-[6px] px-3 py-1.5 text-xs font-medium"
              >
                <Key className="h-3.5 w-3.5 text-accent" />
                API Keys
              </button>
            </div>

          </div>
        </div>
      </header>

      <ApiKeyModal open={keysOpen} onClose={() => setKeysOpen(false)} />
    </>
  )
}
