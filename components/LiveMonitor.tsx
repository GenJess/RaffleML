'use client'

import { useState, useMemo } from 'react'
import { Table, Code, TrendingUp, Clock, Database, RefreshCw, Wifi } from 'lucide-react'
import { LineChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from 'recharts'
import { formatDistanceToNow } from 'date-fns'
import type { FeedRecord, AIAnalysis, ViewMode } from '@/types'

interface Props {
  records: FeedRecord[]
  analysis: AIAnalysis | null
  lastUpdated: number | null
  pollInterval: number
}

function JsonTree({ data, depth = 0 }: { data: unknown; depth?: number }) {
  if (depth > 4) return <span className="text-steel">…</span>
  if (data === null) return <span className="text-red-400">null</span>
  if (typeof data === 'boolean') return <span className="text-amber-400">{String(data)}</span>
  if (typeof data === 'number') return <span className="text-accent">{data}</span>
  if (typeof data === 'string') {
    const short = data.length > 60 ? data.slice(0, 60) + '…' : data
    return <span className="text-emerald-400">"{short}"</span>
  }
  if (Array.isArray(data)) {
    return (
      <span>
        <span className="text-steel">[</span>
        <span className="text-[10px] text-steel"> {data.length} items</span>
        <span className="text-steel">]</span>
      </span>
    )
  }
  if (typeof data === 'object') {
    const entries = Object.entries(data as Record<string, unknown>).slice(0, 6)
    return (
      <span className="block">
        {entries.map(([k, v]) => (
          <span key={k} className="block" style={{ paddingLeft: (depth + 1) * 12 }}>
            <span className="text-accent/80">"{k}"</span>
            <span className="text-steel">: </span>
            <JsonTree data={v} depth={depth + 1} />
          </span>
        ))}
        {Object.keys(data as object).length > 6 && (
          <span className="block text-[10px] text-steel" style={{ paddingLeft: (depth + 1) * 12 }}>
            … {Object.keys(data as object).length - 6} more fields
          </span>
        )}
      </span>
    )
  }
  return <span className="text-parch">{String(data)}</span>
}

function ChartTooltip({ active, payload }: { active?: boolean; payload?: Array<{ value: number; payload: { time: string } }> }) {
  if (!active || !payload?.length) return null
  return (
    <div className="card px-3 py-2 text-xs shadow-lift">
      <p className="text-steel">{payload[0].payload.time}</p>
      <p className="font-semibold text-accent">{payload[0].value?.toFixed(4)}</p>
    </div>
  )
}

export default function LiveMonitor({ records, analysis, lastUpdated, pollInterval }: Props) {
  const [viewMode, setViewMode] = useState<ViewMode>('table')
  const [page, setPage] = useState(0)
  const pageSize = 20

  const numericField = analysis?.targetField

  const chartData = useMemo(() => {
    if (!numericField) return []
    return records
      .filter(r => !isNaN(Number(r[numericField])))
      .slice(-80)
      .map((r, i) => ({
        i,
        time: new Date(r._collected_at).toLocaleTimeString(),
        value: Number(r[numericField]),
      }))
  }, [records, numericField])

  const tableColumns = useMemo(() => {
    if (!records.length) return []
    return Object.keys(records[0]).filter(k => !k.startsWith('_')).slice(0, 8)
  }, [records])

  const pageRecords = records.slice().reverse().slice(page * pageSize, (page + 1) * pageSize)
  const totalPages = Math.ceil(records.length / pageSize)

  const stats = useMemo(() => {
    if (!numericField || !records.length) return null
    const vals = records.map(r => Number(r[numericField])).filter(v => !isNaN(v))
    if (!vals.length) return null
    return {
      mean: vals.reduce((a, b) => a + b, 0) / vals.length,
      max: Math.max(...vals),
      last: vals[vals.length - 1],
    }
  }, [records, numericField])

  if (records.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-16 text-center">
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-[8px] border border-border bg-surface">
          <Wifi className="h-5 w-5 text-steel" />
        </div>
        <p className="text-sm font-medium text-parch">Waiting for data…</p>
        <p className="mt-1 text-[11px] text-steel">Connected. First poll in progress.</p>
      </div>
    )
  }

  return (
    <div className="space-y-3">
      {/* Stats */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <StatPill icon={Database} label="Records"   value={records.length.toLocaleString()} />
        <StatPill icon={Clock}    label="Last poll"  value={lastUpdated ? formatDistanceToNow(lastUpdated, { addSuffix: true }) : '–'} />
        <StatPill icon={RefreshCw} label="Interval" value={`${pollInterval}s`} />
        {stats
          ? <StatPill icon={TrendingUp} label={numericField ?? 'Value'} value={stats.last?.toFixed(4) ?? '–'} sub={`avg ${stats.mean.toFixed(3)}`} />
          : <StatPill icon={TrendingUp} label="Target" value="detecting…" />
        }
      </div>

      {/* View toggle */}
      <div className="flex items-center justify-between">
        <span className="text-[11px] text-steel">{records.length} records collected</span>
        <div className="flex rounded-[6px] border border-border bg-surface p-0.5">
          {([
            { mode: 'table' as ViewMode, icon: Table,      label: 'Table' },
            { mode: 'json'  as ViewMode, icon: Code,       label: 'JSON' },
            { mode: 'chart' as ViewMode, icon: TrendingUp, label: 'Chart' },
          ]).map(({ mode, icon: Icon, label }) => (
            <button
              key={mode}
              onClick={() => setViewMode(mode)}
              className={`flex items-center gap-1.5 rounded-[4px] px-2.5 py-1.5 text-[11px] font-medium transition-all ${
                viewMode === mode
                  ? 'bg-accent/15 text-accent'
                  : 'text-steel hover:text-parch'
              }`}
            >
              <Icon className="h-3 w-3" />
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Content */}
      <div className="card overflow-hidden">
        {viewMode === 'table' && (
          <div className="overflow-x-auto">
            <table className="w-full text-[11px]">
              <thead>
                <tr className="border-b border-border">
                  {tableColumns.map(col => (
                    <th key={col} className={`px-3 py-2.5 text-left font-semibold uppercase tracking-widest text-[9px] ${
                      col === analysis?.targetField ? 'text-accent' : 'text-steel'
                    }`}>
                      {col}
                      {col === analysis?.targetField && <span className="ml-1 text-accent/50">↑</span>}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pageRecords.map((record, i) => (
                  <tr
                    key={record._id}
                    className={`border-b border-border/40 transition-colors hover:bg-card-hover ${i === 0 && page === 0 ? 'bg-accent/4' : ''}`}
                  >
                    {tableColumns.map(col => {
                      const val = record[col]
                      const isTarget = col === analysis?.targetField
                      return (
                        <td key={col} className={`px-3 py-2 font-mono ${isTarget ? 'text-accent font-semibold' : 'text-parch'}`}>
                          {val === null || val === undefined
                            ? <span className="text-border">—</span>
                            : typeof val === 'object'
                            ? <span className="text-steel">{'{…}'}</span>
                            : String(val).slice(0, 40)
                          }
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>

            {totalPages > 1 && (
              <div className="flex items-center justify-between border-t border-border px-3 py-2">
                <span className="text-[10px] text-steel">Page {page + 1} / {totalPages}</span>
                <div className="flex gap-1">
                  {['Prev', 'Next'].map((label, idx) => (
                    <button
                      key={label}
                      onClick={() => setPage(p => p + (idx === 0 ? -1 : 1))}
                      disabled={idx === 0 ? page === 0 : page === totalPages - 1}
                      className="rounded-[4px] px-2 py-1 text-[10px] text-steel disabled:opacity-30 hover:text-parch"
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {viewMode === 'json' && (
          <div className="max-h-[400px] overflow-y-auto p-4 font-mono text-[11px]">
            {pageRecords.slice(0, 5).map(record => (
              <div key={record._id} className="mb-3 rounded-[6px] border border-border bg-surface p-3">
                <span className="mb-1 block text-[9px] text-steel">
                  {new Date(record._collected_at).toLocaleTimeString()}
                </span>
                <JsonTree data={record} />
              </div>
            ))}
          </div>
        )}

        {viewMode === 'chart' && (
          <div className="p-4">
            {chartData.length > 1 ? (
              <>
                <p className="mb-3 text-[11px] text-steel">
                  {numericField ? `${numericField} over time (last ${chartData.length} records)` : 'No numeric field'}
                </p>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={chartData}>
                    <CartesianGrid stroke="#3d3a39" strokeDasharray="3 3" strokeOpacity={0.4} />
                    <XAxis
                      dataKey="time"
                      tick={{ fill: '#8b949e', fontSize: 9 }}
                      tickLine={false}
                      axisLine={{ stroke: '#3d3a39' }}
                    />
                    <YAxis
                      tick={{ fill: '#8b949e', fontSize: 9 }}
                      tickLine={false}
                      axisLine={{ stroke: '#3d3a39' }}
                      width={60}
                    />
                    <Tooltip content={<ChartTooltip />} />
                    <Line
                      type="monotone"
                      dataKey="value"
                      stroke="#00d992"
                      strokeWidth={1.5}
                      dot={false}
                      activeDot={{ r: 4, fill: '#00d992', strokeWidth: 0 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </>
            ) : (
              <p className="py-8 text-center text-[11px] text-steel">
                {numericField
                  ? `Collecting data points… (${chartData.length} so far)`
                  : 'No numeric target field detected. Add a Groq API key for smarter detection.'}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function StatPill({
  icon: Icon, label, value, sub,
}: {
  icon: React.ComponentType<{ className?: string }>
  label: string; value: string; sub?: string
}) {
  return (
    <div className="flex items-center gap-2.5 rounded-[8px] border border-border bg-surface px-3 py-2.5 shadow-inner">
      <Icon className="h-4 w-4 shrink-0 text-accent/60" />
      <div className="min-w-0">
        <p className="text-[9px] font-semibold uppercase tracking-widest text-steel">{label}</p>
        <p className="truncate font-mono text-xs font-semibold text-snow">{value}</p>
        {sub && <p className="text-[10px] font-mono text-steel">{sub}</p>}
      </div>
    </div>
  )
}
