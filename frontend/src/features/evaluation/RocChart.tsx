import { useState, useMemo } from "react"
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts"

interface RocChartProps {
  systems: Record<string, Record<string, unknown>>
}

const PALETTE = [
  "hsl(var(--chart-1))",
  "hsl(var(--chart-2))",
  "hsl(var(--chart-3))",
  "hsl(var(--chart-4))",
  "hsl(var(--chart-5))",
  "hsl(var(--chart-6))",
  "hsl(var(--chart-7))",
]

export function RocChart({ systems }: RocChartProps) {
  const [hiddenSeries, setHiddenSeries] = useState<Set<string>>(new Set())

  // Parse systems that have roc curves
  const validSystems = useMemo(() => {
    return Object.entries(systems)
      .filter(([_, data]) => {
        const roc = data.roc as { fpr?: number[]; tpr?: number[] } | undefined
        return (
          roc &&
          Array.isArray(roc.fpr) &&
          Array.isArray(roc.tpr) &&
          roc.fpr.length > 0
        )
      })
      .map(([name, data]) => {
        const roc = data.roc as { fpr: number[]; tpr: number[] }
        return {
          name,
          points: roc.fpr.map((fpr, i) => ({
            fpr,
            tpr: roc.tpr[i] ?? 0,
          })),
        }
      })
  }, [systems])

  // Build unified data map keyed by FPR
  const chartData = useMemo(() => {
    const map = new Map<number, Record<string, number>>()

    validSystems.forEach((s) => {
      s.points.forEach((pt) => {
        if (!map.has(pt.fpr)) {
          map.set(pt.fpr, { fpr: pt.fpr })
        }
        const row = map.get(pt.fpr)!
        row[s.name] = pt.tpr
      })
    })

    return Array.from(map.values()).sort((a, b) => a.fpr - b.fpr)
  }, [validSystems])

  if (validSystems.length === 0) {
    return null
  }

  const toggleSeries = (name: string) => {
    setHiddenSeries((prev) => {
      const next = new Set(prev)
      if (next.has(name)) {
        next.delete(name)
      } else {
        next.add(name)
      }
      return next
    })
  }

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3.5 shadow-sm">
      <div className="flex items-center justify-between pb-1">
        <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
          Receiver Operating Characteristic (ROC)
        </span>
        <span className="text-[11px] text-muted-foreground font-mono">
          Log FAR Axis (10⁻⁴ to 1.0)
        </span>
      </div>

      <div style={{ width: "100%", height: 280 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={chartData}
            margin={{ top: 8, right: 12, left: 0, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
            <XAxis
              dataKey="fpr"
              type="number"
              scale="log"
              domain={[0.0001, 1]}
              stroke="hsl(var(--muted-foreground))"
              fontSize={10}
              tickLine={false}
              tickFormatter={(v) => {
                if (v <= 0.0001) return "10⁻⁴"
                if (v <= 0.001) return "10⁻³"
                if (v <= 0.01) return "1%"
                if (v <= 0.1) return "10%"
                return "100%"
              }}
              label={{
                value: "False Acceptance Rate (FAR)",
                position: "insideBottomRight",
                offset: -4,
                fontSize: 10,
                fill: "hsl(var(--muted-foreground))",
              }}
            />
            <YAxis
              domain={[0.6, 1.0]}
              stroke="hsl(var(--muted-foreground))"
              fontSize={10}
              tickLine={false}
              tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
              label={{
                value: "True Acceptance Rate (TAR)",
                angle: -90,
                position: "insideLeft",
                fontSize: 10,
                fill: "hsl(var(--muted-foreground))",
              }}
            />
            <Tooltip
              content={({ active, payload, label }) => {
                if (!active || !payload?.length) return null
                return (
                  <div className="rounded-md border border-border bg-popover/95 p-2 text-xs shadow-md backdrop-blur-sm font-mono">
                    <div className="font-semibold text-foreground border-b border-border pb-1 mb-1">
                      FAR: {typeof label === "number" ? label.toExponential(2) : label}
                    </div>
                    <div className="flex flex-col gap-1">
                      {payload.map((item) => (
                        <div
                          key={String(item.name)}
                          className="flex items-center justify-between gap-3 text-[11px]"
                        >
                          <span
                            className="flex items-center gap-1.5"
                            style={{ color: item.color }}
                          >
                            <span
                              className="h-2 w-2 rounded-full"
                              style={{ backgroundColor: item.color }}
                            />
                            {item.name}:
                          </span>
                          <span className="font-bold text-foreground">
                            {typeof item.value === "number"
                              ? `${(item.value * 100).toFixed(1)}%`
                              : item.value}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )
              }}
            />
            <Legend
              onClick={(e) => toggleSeries(String(e.dataKey))}
              wrapperStyle={{ fontSize: 11, cursor: "pointer", paddingTop: 4 }}
            />
            {validSystems.map((s, idx) => {
              const color = PALETTE[idx % PALETTE.length]
              const isHidden = hiddenSeries.has(s.name)
              return (
                <Line
                  key={s.name}
                  type="monotone"
                  dataKey={s.name}
                  stroke={color}
                  strokeWidth={s.name.includes("fused_gate") ? 2.5 : 1.5}
                  dot={false}
                  hide={isHidden}
                  opacity={isHidden ? 0.2 : 1}
                />
              )
            })}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

