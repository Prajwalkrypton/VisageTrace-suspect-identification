import type { RunDetail, SeriesPoint } from "@/api/types"
import { Card, CardContent } from "@/components/ui/card"
import { TrendingUp, Award, Target, Sparkles, ShieldCheck } from "lucide-react"

interface KpiTilesProps {
  run: RunDetail
  epochSeries?: Record<string, SeriesPoint[]>
}

export function KpiTiles({ run, epochSeries }: KpiTilesProps) {
  const best = run.best ?? {}

  const getDelta = (metric: string, bestVal: number | undefined) => {
    if (bestVal == null) return null
    const series = epochSeries?.[metric]
    if (!series || series.length === 0 || series[0].y == null) return null
    const firstVal = series[0].y
    const diff = bestVal - firstVal
    return {
      diff,
      firstVal,
      firstEpoch: series[0].x,
    }
  }

  const kpis = [
    {
      title: "Best Val Rank-1",
      metric: "val_rank1",
      value: best.val_rank1,
      icon: Award,
      isPercentage: true,
    },
    {
      title: "Val Rank-3",
      metric: "val_rank3",
      value: best.val_rank3,
      icon: Target,
      isPercentage: true,
    },
    {
      title: "Val AUC",
      metric: "val_auc",
      value: best.val_auc,
      icon: ShieldCheck,
      isPercentage: false,
    },
    {
      title: "Val Identity Cosine",
      metric: "val_id_cos",
      value: best.val_id_cos,
      icon: Sparkles,
      isPercentage: false,
    },
  ]

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
      {kpis.map((kpi) => {
        const Icon = kpi.icon
        const val = kpi.value
        const delta = getDelta(kpi.metric, val)
        const formattedVal =
          val != null
            ? kpi.isPercentage
              ? `${(val * 100).toFixed(1)}%`
              : val.toFixed(3)
            : "—"

        return (
          <Card key={kpi.title} className="bg-card/70 border-border shadow-xs">
            <CardContent className="p-3.5 flex flex-col justify-between h-full gap-2">
              <div className="flex items-center justify-between text-muted-foreground">
                <span className="text-xs font-medium uppercase tracking-wider">
                  {kpi.title}
                </span>
                <Icon className="h-4 w-4 text-primary/80" />
              </div>

              <div className="flex items-baseline justify-between gap-2">
                <div className="text-2xl font-bold font-mono tracking-tight text-foreground">
                  {formattedVal}
                </div>

                {delta && (
                  <div
                    className={`flex items-center text-[11px] font-mono font-medium ${
                      delta.diff >= 0 ? "text-emerald-500" : "text-amber-500"
                    }`}
                    title={`First eval at epoch ${delta.firstEpoch}: ${delta.firstVal}`}
                  >
                    <TrendingUp
                      className={`h-3 w-3 mr-0.5 ${
                        delta.diff < 0 ? "rotate-180" : ""
                      }`}
                    />
                    <span>
                      {delta.diff >= 0 ? "+" : ""}
                      {kpi.isPercentage
                        ? `${(delta.diff * 100).toFixed(1)}%`
                        : delta.diff.toFixed(3)}
                    </span>
                  </div>
                )}
              </div>
            </CardContent>
          </Card>
        )
      })}
    </div>
  )
}

