import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import type { RunSummary } from "@/api/types"
import { formatRelativeTime } from "@/lib/format"
import { Layers } from "lucide-react"

interface RunPickerProps {
  runs: RunSummary[]
  selectedRunId?: string
  onSelectRun: (runId: string) => void
}

export function RunPicker({
  runs,
  selectedRunId,
  onSelectRun,
}: RunPickerProps) {
  const groups: Record<string, RunSummary[]> = {
    "M2 GAN 1.0": [],
    "M3 GAN 2.0": [],
    "M4 Fusion": [],
    "Other Runs": [],
  }

  runs.forEach((run) => {
    const phaseUpper = (run.phase || "").toUpperCase()
    if (phaseUpper.includes("M2") || run.run_id.includes("M2")) {
      groups["M2 GAN 1.0"].push(run)
    } else if (phaseUpper.includes("M3") || run.run_id.includes("M3")) {
      groups["M3 GAN 2.0"].push(run)
    } else if (phaseUpper.includes("M4") || run.run_id.includes("M4")) {
      groups["M4 Fusion"].push(run)
    } else {
      groups["Other Runs"].push(run)
    }
  })

  const selectedRun = runs.find((r) => r.run_id === selectedRunId)

  return (
    <div className="flex items-center gap-2">
      <div className="flex items-center gap-1.5 text-xs text-muted-foreground font-medium">
        <Layers className="h-4 w-4 text-primary" />
        <span>Run:</span>
      </div>
      <Select
        value={selectedRunId}
        onValueChange={(val) => {
          if (val) onSelectRun(val)
        }}
      >
        <SelectTrigger className="w-[300px] h-8 text-xs font-mono bg-muted/30">
          <SelectValue placeholder="Select a training run">
            {selectedRun ? (
              <span className="truncate">
                {selectedRun.title || selectedRun.run_id}
              </span>
            ) : (
              "Select a training run"
            )}
          </SelectValue>
        </SelectTrigger>
        <SelectContent className="max-h-80">
          {Object.entries(groups).map(([groupTitle, groupRuns]) => {
            if (groupRuns.length === 0) return null
            return (
              <SelectGroup key={groupTitle}>
                <SelectLabel className="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
                  {groupTitle}
                </SelectLabel>
                {groupRuns.map((r) => (
                  <SelectItem
                    key={r.run_id}
                    value={r.run_id}
                    className="text-xs cursor-pointer py-1.5"
                  >
                    <div className="flex flex-col gap-0.5">
                      <div className="font-medium text-foreground">
                        {r.title}
                      </div>
                      <div className="flex items-center gap-2 text-[10px] text-muted-foreground font-mono">
                        <span>{r.run_id}</span>
                        {r.best_epoch != null && (
                          <span className="text-primary font-semibold">
                            best ep {r.best_epoch}
                          </span>
                        )}
                        {r.started_at && (
                          <span>• {formatRelativeTime(r.started_at)}</span>
                        )}
                      </div>
                    </div>
                  </SelectItem>
                ))}
              </SelectGroup>
            )
          })}
        </SelectContent>
      </Select>
    </div>
  )
}

