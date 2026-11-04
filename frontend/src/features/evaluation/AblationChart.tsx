import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts"

interface AblationRow {
  row: string
  description?: string
  rank1?: number
  rank3?: number
  auc?: number
}

interface AblationChartProps {
  ablations: AblationRow[]
}

export function AblationChart({ ablations }: AblationChartProps) {
  if (!ablations || ablations.length === 0) {
    return null
  }

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3.5 shadow-sm">
      <div className="flex items-center justify-between pb-1">
        <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
          Architecture & Loss Ablation Comparison
        </span>
        <span className="text-[11px] text-muted-foreground font-mono">
          Rank-1 vs Rank-3 vs AUC
        </span>
      </div>

      <div style={{ width: "100%", height: 280 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={ablations}
            margin={{ top: 8, right: 12, left: 0, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
            <XAxis
              dataKey="row"
              stroke="hsl(var(--muted-foreground))"
              fontSize={11}
              tickLine={false}
            />
            <YAxis
              domain={[0.7, 1.0]}
              stroke="hsl(var(--muted-foreground))"
              fontSize={10}
              tickLine={false}
              tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
            />
            <Tooltip
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null
                const item = payload[0].payload as AblationRow
                return (
                  <div className="rounded-md border border-border bg-popover/95 p-2 text-xs shadow-md backdrop-blur-sm font-mono max-w-xs">
                    <div className="font-semibold text-foreground border-b border-border pb-1 mb-1">
                      {item.row}: {item.description}
                    </div>
                    <div className="flex flex-col gap-1">
                      {item.rank1 != null && (
                        <div className="flex justify-between gap-3 text-[11px]">
                          <span className="text-primary font-medium">Rank-1:</span>
                          <span className="font-bold text-foreground">
                            {(item.rank1 * 100).toFixed(1)}%
                          </span>
                        </div>
                      )}
                      {item.rank3 != null && (
                        <div className="flex justify-between gap-3 text-[11px]">
                          <span style={{ color: "hsl(var(--chart-2))" }} className="font-medium">
                            Rank-3:
                          </span>
                          <span className="font-bold text-foreground">
                            {(item.rank3 * 100).toFixed(1)}%
                          </span>
                        </div>
                      )}
                      {item.auc != null && (
                        <div className="flex justify-between gap-3 text-[11px]">
                          <span style={{ color: "hsl(var(--chart-3))" }} className="font-medium">
                            AUC:
                          </span>
                          <span className="font-bold text-foreground">
                            {item.auc.toFixed(3)}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                )
              }}
            />
            <Legend wrapperStyle={{ fontSize: 11, paddingTop: 4 }} />
            <Bar
              dataKey="rank1"
              name="Rank-1"
              fill="hsl(var(--chart-1))"
              radius={[3, 3, 0, 0]}
            />
            <Bar
              dataKey="rank3"
              name="Rank-3"
              fill="hsl(var(--chart-2))"
              radius={[3, 3, 0, 0]}
            />
            <Bar
              dataKey="auc"
              name="AUC"
              fill="hsl(var(--chart-3))"
              radius={[3, 3, 0, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

