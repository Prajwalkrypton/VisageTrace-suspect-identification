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
  "#3b82f6",
  "#f59e0b",
  "#10b981",
  "#f43f5e",
  "#a78bfa",
  "#22d3ee",
  "#a1a1aa",
];

// Resolved literal colours — SVG presentation attributes cannot process CSS var()
const C = {
  grid:       "#27272a",
  axis:       "#52525b",
  tick:       "#a1a1aa",
  label:      "#71717a",
  caution:    "#f59e0b",
  tooltipBg:  "#18181b",
  tooltipBdr: "#3f3f46",
};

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

  const activeSeries = useMemo(() => {
    return series.filter(
      (s) => Array.isArray(s.points) && s.points.length > 0
    );
  }, [series]);

  const hasSecondaryAxis = activeSeries.some((s) => s.yAxisId === "right");

  const chartData = useMemo(() => {
    if (activeSeries.length === 0) return [];
    const map = new Map<number, Record<string, number | null>>();

    activeSeries.forEach((s) => {
      const smoothed =
        allowSmoothing && smoothingWeight > 0
          ? applyEmaSmoothing(s.points ?? [], smoothingWeight)
          : s.points ?? [];

      smoothed.forEach((pt) => {
        if (!map.has(pt.x)) map.set(pt.x, { x: pt.x });
        map.get(pt.x)![s.name] = pt.y;
      });
    });

    return Array.from(map.values()).sort(
      (a, b) => (a.x as number) - (b.x as number)
    );
  }, [activeSeries, allowSmoothing, smoothingWeight]);

  const toggleSeries = (name: string) => {
    setHiddenSeries((prev) => {
      const next = new Set(prev);
      next.has(name) ? next.delete(name) : next.add(name);
      return next;
    });
  };

  if (activeSeries.length === 0) return null;

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 shadow-sm">
      {/* Header */}
      <div className="flex items-center justify-between pb-1 flex-wrap gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-zinc-300">
          {title}
        </span>

        <div className="flex items-center gap-2">
          {allowSmoothing && (
            <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
              <span>Smooth</span>
              <Select
                value={String(smoothingWeight)}
                onValueChange={(v) => setSmoothingWeight(Number(v))}
              >
                <SelectTrigger className="h-6 w-20 text-[11px] px-2 bg-zinc-800 border-zinc-700 text-zinc-300">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-zinc-900 border-zinc-700 text-zinc-300">
                  <SelectItem value="0" className="text-xs">None</SelectItem>
                  <SelectItem value="0.6" className="text-xs">0.6 EMA</SelectItem>
                  <SelectItem value="0.9" className="text-xs">0.9 EMA</SelectItem>
                </SelectContent>
              </Select>
            </div>
          )}

          {allowLogY && (
            <Button
              size="sm"
              variant={logY ? "secondary" : "ghost"}
              onClick={() => setLogY((v) => !v)}
              className="h-6 px-2 text-[11px] font-mono border border-zinc-700 text-zinc-400 hover:text-zinc-200 hover:border-zinc-500"
            >
              Log y
            </Button>
          )}
        </div>
      </div>

      {/* Chart */}
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={chartData}
            margin={{ top: 8, right: 16, left: -4, bottom: 16 }}
          >
            <CartesianGrid
              strokeDasharray="3 3"
              stroke={C.grid}
              opacity={0.8}
            />

            <XAxis
              dataKey="x"
              stroke={C.axis}
              tick={{ fill: C.tick, fontSize: 10 }}
              tickLine={false}
              axisLine={{ stroke: C.axis }}
              label={{
                value: xLabel,
                position: "insideBottomRight",
                offset: -4,
                fontSize: 10,
                fill: C.label,
              }}
            />

            <YAxis
              yAxisId="left"
              stroke={C.axis}
              tick={{ fill: C.tick, fontSize: 10 }}
              tickLine={false}
              axisLine={{ stroke: C.axis }}
              scale={logY ? "log" : "auto"}
              domain={logY ? ["auto", "auto"] : [0, "auto"]}
              label={
                yLabel
                  ? {
                      value: yLabel,
                      angle: -90,
                      position: "insideLeft",
                      fontSize: 10,
                      fill: C.label,
                    }
                  : undefined
              }
            />

            {hasSecondaryAxis && (
              <YAxis
                yAxisId="right"
                orientation="right"
                stroke={C.axis}
                tick={{ fill: C.tick, fontSize: 10 }}
                tickLine={false}
                axisLine={{ stroke: C.axis }}
                label={
                  secondaryYLabel
                    ? {
                        value: secondaryYLabel,
                        angle: 90,
                        position: "insideRight",
                        fontSize: 10,
                        fill: C.label,
                      }
                    : undefined
                }
              />
            )}

            {warningBand && (
              <ReferenceArea
                yAxisId="left"
                y1={warningBand.min}
                y2={warningBand.max}
                fill={C.caution}
                fillOpacity={0.08}
                stroke={C.caution}
                strokeDasharray="2 2"
                label={{
                  value: warningBand.label,
                  fill: C.caution,
                  fontSize: 9,
                  position: "top",
                }}
              />
            )}

            <Tooltip
              cursor={{ stroke: "#52525b", strokeWidth: 1, strokeDasharray: "3 3" }}
              content={({ active, payload, label }) => {
                if (!active || !payload || payload.length === 0) return null;
                return (
                  <div
                    style={{
                      background: C.tooltipBg,
                      border: `1px solid ${C.tooltipBdr}`,
                      borderRadius: 6,
                      padding: "8px 10px",
                      fontSize: 11,
                      fontFamily: "monospace",
                      boxShadow: "0 4px 16px rgba(0,0,0,0.5)",
                    }}
                  >
                    <div
                      style={{
                        color: C.tick,
                        fontSize: 10,
                        paddingBottom: 4,
                        marginBottom: 4,
                        borderBottom: `1px solid ${C.grid}`,
                      }}
                    >
                      {xLabel}: {label}
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                      {payload.map((item) => (
                        <div
                          key={item.dataKey as string}
                          style={{ display: "flex", justifyContent: "space-between", gap: 16 }}
                        >
                          <span style={{ display: "flex", alignItems: "center", gap: 6, color: C.tick }}>
                            <span
                              style={{
                                display: "inline-block",
                                width: 8,
                                height: 8,
                                borderRadius: "50%",
                                backgroundColor: item.color,
                                flexShrink: 0,
                              }}
                            />
                            {item.name}
                          </span>
                          <span style={{ color: "#fafafa", fontWeight: 600, tabularNums: true } as React.CSSProperties}>
                            {typeof item.value === "number" ? item.value.toFixed(4) : "—"}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              }}
            />

            <Legend
              verticalAlign="bottom"
              height={28}
              onClick={(e) => e && toggleSeries(e.dataKey as string)}
              formatter={(value, entry) => {
                const isHidden = hiddenSeries.has(entry.dataKey as string);
                return (
                  <span
                    className={cn(
                      "text-[11px] cursor-pointer select-none transition-opacity",
                      isHidden ? "opacity-30 line-through text-zinc-500" : "text-zinc-200"
                    )}
                  >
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
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                  hide={isHidden}
                  strokeOpacity={isHidden ? 0 : 1}
                />
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
