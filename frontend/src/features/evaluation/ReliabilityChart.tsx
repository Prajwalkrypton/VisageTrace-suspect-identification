import {
  ResponsiveContainer,
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts"
import { Badge } from "@/components/ui/badge"

interface CalibrationData {
  temperature?: number
  ece?: number
  threshold?: number
  bins?: {
    bin: string
    confidence: number
    accuracy: number
    count: number
  }[]
}

interface ReliabilityChartProps {
  calibration?: CalibrationData
}

export function ReliabilityChart({ calibration }: ReliabilityChartProps) {
  if (!calibration || !calibration.bins || calibration.bins.length === 0) {
    return null
  }

  // Add ideal diagonal target line points (y = confidence)
  const chartData = calibration.bins.map((b) => ({
    ...b,
    ideal: b.confidence,
  }))

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3.5 shadow-sm">
      <div className="flex items-center justify-between pb-1 flex-wrap gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
          Confidence Calibration & Reliability Diagram
        </span>

        <div className="flex items-center gap-2">
          {calibration.temperature != null && (
            <Badge variant="outline" className="font-mono text-[11px] px-1.5 h-5">
              T = {calibration.temperature.toFixed(2)}
            </Badge>
          )}
          {calibration.ece != null && (
            <Badge variant="outline" className="font-mono text-[11px] px-1.5 h-5 text-emerald-500 border-emerald-500/40">
              ECE = {(calibration.ece * 100).toFixed(2)}%
            </Badge>
          )}
        </div>
      </div>

      <div style={{ width: "100%", height: 280 }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={chartData}
            margin={{ top: 8, right: 12, left: 0, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
            <XAxis
              dataKey="bin"
              stroke="hsl(var(--muted-foreground))"
              fontSize={10}
              tickLine={false}
              label={{
                value: "Confidence Bin",
                position: "insideBottomRight",
                offset: -4,
                fontSize: 10,
                fill: "hsl(var(--muted-foreground))",
              }}
            />
            <YAxis
              domain={[0, 1.0]}
              stroke="hsl(var(--muted-foreground))"
              fontSize={10}
              tickLine={false}
              tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
              label={{
                value: "Observed Accuracy",
                angle: -90,
                position: "insideLeft",
                fontSize: 10,
                fill: "hsl(var(--muted-foreground))",
              }}
            />
            <Tooltip
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null
                const item = payload[0].payload as {
                  bin: string
                  confidence: number
                  accuracy: number
                  count: number
                }
                return (
                  <div className="rounded-md border border-border bg-popover/95 p-2 text-xs shadow-md backdrop-blur-sm font-mono">
                    <div className="font-semibold text-foreground border-b border-border pb-1 mb-1">
                      Bin: {item.bin}
                    </div>
                    <div className="flex flex-col gap-1 text-[11px]">
                      <div className="flex justify-between gap-3">
                        <span className="text-muted-foreground">Accuracy:</span>
                        <span className="font-bold text-foreground">
                          {(item.accuracy * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between gap-3">
                        <span className="text-muted-foreground">Confidence:</span>
                        <span className="font-mono text-primary">
                          {(item.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between gap-3">
                        <span className="text-muted-foreground">Pair Count:</span>
                        <span className="font-mono">{item.count}</span>
                      </div>
                    </div>
                  </div>
                )
              }}
            />
            <Legend wrapperStyle={{ fontSize: 11, paddingTop: 4 }} />
            <Bar
              dataKey="accuracy"
              name="Observed Accuracy"
              fill="hsl(var(--chart-1))"
              radius={[3, 3, 0, 0]}
            />
            <Line
              type="monotone"
              dataKey="ideal"
              name="Perfect Calibration (y = x)"
              stroke="hsl(var(--chart-4))"
              strokeDasharray="4 4"
              strokeWidth={2}
              dot={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

