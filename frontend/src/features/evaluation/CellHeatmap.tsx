import { useState } from "react"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Grid, Eye } from "lucide-react"

interface CellHeatmapProps {
  perCellRank1?: Record<string, Record<string, number>>
  detectionRate?: Record<string, number>
}

const OCCLUSIONS = ["none", "sunglasses", "mask", "both"]
const QUALITIES = ["clean", "degraded"]

export function CellHeatmap({
  perCellRank1 = {},
  detectionRate,
}: CellHeatmapProps) {
  const systemNames = Object.keys(perCellRank1)
  const [selectedSystem, setSelectedSystem] = useState<string>(
    systemNames[0] || "fused_gate"
  )

  const activeCells = perCellRank1[selectedSystem] || {}

  // Function to calculate heat color between --heat-0 and --heat-1
  // --heat-0 is #27272a (dark zinc), --heat-1 is #3b82f6 (vivid blue)
  const getCellBg = (val: number | undefined): React.CSSProperties | undefined => {
    if (val == null) return undefined
    // Scale normalized between 0.70 (0) and 1.00 (1)
    const norm = Math.max(0, Math.min(1, (val - 0.7) / 0.3))
    // We can use an inline rgba or style with opacity of --heat-1
    return {
      backgroundColor: `color-mix(in srgb, var(--heat-1) ${Math.round(
        norm * 85 + 15
      )}%, var(--heat-0))`,
    }
  }

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-border bg-card p-3.5 shadow-sm">
      {/* Header with system selector */}
      <div className="flex items-center justify-between flex-wrap gap-2 pb-1 border-b border-border/60">
        <div className="flex items-center gap-2">
          <Grid className="h-4 w-4 text-primary" />
          <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
            Per-Cell Rank-1 Heatmap (4×2 Grid)
          </span>
        </div>

        {systemNames.length > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-muted-foreground">System:</span>
            <Select
              value={selectedSystem}
              onValueChange={setSelectedSystem}
            >
              <SelectTrigger className="h-7 w-[160px] text-xs font-mono bg-muted/30">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {systemNames.map((name) => (
                  <SelectItem key={name} value={name} className="text-xs font-mono">
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
        {/* Heatmap 4x2 Grid */}
        <div className="flex flex-col gap-2">
          <span className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
            Occlusion × Quality Rank-1 Accuracy
          </span>
          <div className="rounded-lg border border-border overflow-hidden bg-muted/10">
            {/* Header row: Quality labels */}
            <div className="grid grid-cols-3 bg-muted/40 border-b border-border text-[11px] font-semibold text-muted-foreground p-2 text-center uppercase tracking-wider">
              <span className="text-left pl-2">Occlusion</span>
              <span>Clean</span>
              <span>Degraded</span>
            </div>

            {/* Rows: 4 occlusions */}
            {OCCLUSIONS.map((occ) => {
              const cleanKey = `${occ}/clean`
              const degKey = `${occ}/degraded`
              const cleanVal = activeCells[cleanKey]
              const degVal = activeCells[degKey]

              return (
                <div
                  key={occ}
                  className="grid grid-cols-3 border-b border-border/40 last:border-b-0 text-xs font-mono items-center"
                >
                  <div className="p-2.5 font-medium text-foreground bg-muted/20 capitalize pl-4">
                    {occ}
                  </div>

                  <div
                    style={getCellBg(cleanVal)}
                    className="p-2.5 text-center font-bold text-white transition-colors"
                  >
                    {cleanVal != null ? `${(cleanVal * 100).toFixed(1)}%` : "—"}
                  </div>

                  <div
                    style={getCellBg(degVal)}
                    className="p-2.5 text-center font-bold text-white transition-colors border-l border-border/30"
                  >
                    {degVal != null ? `${(degVal * 100).toFixed(1)}%` : "—"}
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {/* Detection Rate Table */}
        {detectionRate && (
          <div className="flex flex-col gap-2">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
              <Eye className="h-3.5 w-3.5 text-primary" />
              <span>Face Detection Rate (YuNet / RetinaFace)</span>
            </div>

            <div className="rounded-lg border border-border overflow-hidden bg-muted/10 text-xs font-mono">
              <div className="grid grid-cols-2 bg-muted/40 border-b border-border text-[11px] font-semibold text-muted-foreground p-2 uppercase tracking-wider">
                <span className="pl-2">Degradation Cell</span>
                <span className="text-right pr-2">Det. Rate</span>
              </div>
              <div className="divide-y divide-border/40">
                {OCCLUSIONS.flatMap((occ) =>
                  QUALITIES.map((q) => {
                    const key = `${occ}/${q}`
                    const rate = detectionRate[key]
                    return (
                      <div
                        key={key}
                        className="flex items-center justify-between p-2 hover:bg-muted/10"
                      >
                        <span className="text-muted-foreground pl-2">{key}</span>
                        <span className="font-semibold text-foreground pr-2">
                          {rate != null ? `${(rate * 100).toFixed(1)}%` : "—"}
                        </span>
                      </div>
                    )
                  })
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
