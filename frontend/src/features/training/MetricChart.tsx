import { useState, useMemo } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceArea,
} from "recharts";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { applyEmaSmoothing } from "@/lib/smoothing";
import type { SeriesPoint } from "@/api/types";
import { cn } from "@/lib/utils";

export interface MetricSeriesSpec {
  name: string;
  label?: string;
  color?: string;
  points?: SeriesPoint[] | null;
  yAxisId?: "left" | "right";
}

interface WarningBand {
  min: number;
  max: number;
  label: string;
}

interface MetricChartProps {
  title: string;
  series: MetricSeriesSpec[];
  xLabel?: string;
  yLabel?: string;
  secondaryYLabel?: string;
  allowSmoothing?: boolean;
  allowLogY?: boolean;
  warningBand?: WarningBand;
  height?: number;
}

const PALETTE = [
  "hsl(var(--chart-1))",
  "hsl(var(--chart-2))",
  "hsl(var(--chart-3))",
  "hsl(var(--chart-4))",
  "hsl(var(--chart-5))",
  "hsl(var(--chart-6))",
  "hsl(var(--chart-7))",
];

export function MetricChart({
  title,
  series,
  xLabel = "Epoch",
  yLabel,
  secondaryYLabel,
  allowSmoothing = false,
  allowLogY = false,
  warningBand,
  height = 260,
}: MetricChartProps) {
  const [smoothingWeight, setSmoothingWeight] = useState<number>(0);
  const [logY, setLogY] = useState<boolean>(false);
  const [hiddenSeries, setHiddenSeries] = useState<Set<string>>(new Set());

  // Filter out absent series (missing or empty points)
  const activeSeries = useMemo(() => {
    return series.filter(
      (s) => Array.isArray(s.points) && s.points.length > 0
    );
  }, [series]);

  const hasSecondaryAxis = activeSeries.some((s) => s.yAxisId === "right");

  // Build unified tabular data rows grouped by X
  const chartData = useMemo(() => {
    if (activeSeries.length === 0) return [];
    const map = new Map<number, Record<string, number | null>>();

    activeSeries.forEach((s) => {
      const smoothed = allowSmoothing && smoothingWeight > 0
        ? applyEmaSmoothing(s.points ?? [], smoothingWeight)
        : s.points ?? [];

      smoothed.forEach((pt) => {
        if (!map.has(pt.x)) {
          map.set(pt.x, { x: pt.x });
        }
        const row = map.get(pt.x)!;
        row[s.name] = pt.y;
      });
    });

    return Array.from(map.values()).sort((a, b) => (a.x as number) - (b.x as number));
  }, [activeSeries, allowSmoothing, smoothingWeight]);

  const toggleSeries = (name: string) => {
    setHiddenSeries((prev) => {
      const next = new Set(prev);
      if (next.has(name)) {
        next.delete(name);
      } else {
        next.add(name);
      }
      return next;
    });
  };

  // If no series are present, render nothing (no empty axes per spec)
  if (activeSeries.length === 0) {
    return null;
  }

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3.5 shadow-sm">
      {/* Header controls */}
      <div className="flex items-center justify-between pb-1 flex-wrap gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
          {title}
        </span>

        <div className="flex items-center gap-2">
          {/* Smoothing selector */}
          {allowSmoothing && (
            <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <span>Smooth</span>
              <Select
                value={String(smoothingWeight)}
                onValueChange={(v) => setSmoothingWeight(Number(v))}
              >
                <SelectTrigger className="h-6 w-20 text-[11px] px-2 bg-muted/30">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="0" className="text-xs">None</SelectItem>
                  <SelectItem value="0.6" className="text-xs">0.6 EMA</SelectItem>
                  <SelectItem value="0.9" className="text-xs">0.9 EMA</SelectItem>
                </SelectContent>
              </Select>
            </div>
          )}

          {/* Log Y toggle */}
          {allowLogY && (
            <Button
              size="sm"
              variant={logY ? "secondary" : "ghost"}
              onClick={() => setLogY((v) => !v)}
              className="h-6 px-2 text-[11px] font-mono border border-border/40"
            >
              Log y
            </Button>
          )}
        </div>
      </div>

      {/* Chart container */}
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" opacity={0.5} />
            <XAxis
              dataKey="x"
              stroke="hsl(var(--muted-foreground))"
              fontSize={10}
              tickLine={false}
              unit=""
              label={{ value: xLabel, position: "insideBottomRight", offset: -4, fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
            />
            <YAxis
              yAxisId="left"
              stroke="hsl(var(--muted-foreground))"
              fontSize={10}
              tickLine={false}
              scale={logY ? "log" : "auto"}
              domain={logY ? ["auto", "auto"] : [0, "auto"]}
              label={yLabel ? { value: yLabel, angle: -90, position: "insideLeft", fontSize: 10, fill: "hsl(var(--muted-foreground))" } : undefined}
            />

            {hasSecondaryAxis && (
              <YAxis
                yAxisId="right"
                orientation="right"
                stroke="hsl(var(--muted-foreground))"
                fontSize={10}
                tickLine={false}
                label={secondaryYLabel ? { value: secondaryYLabel, angle: 90, position: "insideRight", fontSize: 10, fill: "hsl(var(--muted-foreground))" } : undefined}
              />
            )}

            {/* Warning band e.g. 0.85 gap warning for discriminator */}
            {warningBand && (
              <ReferenceArea
                yAxisId="left"
                y1={warningBand.min}
                y2={warningBand.max}
                fill="hsl(var(--caution))"
                fillOpacity={0.12}
                stroke="hsl(var(--caution))"
                strokeDasharray="2 2"
                label={{ value: warningBand.label, fill: "hsl(var(--caution))", fontSize: 9, position: "top" }}
              />
            )}

            <Tooltip
              content={({ active, payload, label }) => {
                if (!active || !payload || payload.length === 0) return null;
                return (
                  <div className="rounded border border-border bg-card/95 p-2 shadow-md backdrop-blur-sm text-xs font-mono">
                    <div className="text-[10px] text-muted-foreground pb-1 border-b border-border/40">
                      {xLabel}: {label}
                    </div>
                    <div className="flex flex-col gap-1 pt-1">
                      {payload.map((item) => (
                        <div key={item.dataKey as string} className="flex items-center justify-between gap-3">
                          <span className="flex items-center gap-1.5 text-muted-foreground">
                            <span className="h-2 w-2 rounded-full" style={{ backgroundColor: item.color }} />
                            {item.name}:
                          </span>
                          <span className="font-semibold text-foreground tabular-nums">
                            {typeof item.value === "number" ? item.value.toFixed(4) : "—"}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              }}
            />

            {/* Clickable legend to toggle series */}
            <Legend
              verticalAlign="bottom"
              height={28}
              onClick={(e) => e && toggleSeries(e.dataKey as string)}
              formatter={(value, entry) => {
                const isHidden = hiddenSeries.has(entry.dataKey as string);
                return (
                  <span className={cn("text-[11px] cursor-pointer select-none transition-opacity", isHidden ? "opacity-35 line-through" : "text-foreground")}>
                    {value}
                  </span>
                );
              }}
            />

            {activeSeries.map((s, idx) => {
              const color = s.color ?? PALETTE[idx % PALETTE.length];
              const isHidden = hiddenSeries.has(s.name);
              return (
                <Line
                  key={s.name}
                  yAxisId={s.yAxisId ?? "left"}
                  type="monotone"
                  dataKey={s.name}
                  name={s.label ?? s.name}
                  stroke={color}
                  strokeWidth={1.75}
                  dot={false}
                  isAnimationActive={false}
                  hide={isHidden}
                />
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
