import type { RunDetail, Artifact } from "@/api/types"
import { AlertCircle, CheckCircle2, ShieldAlert } from "lucide-react"
import { Badge } from "@/components/ui/badge"

interface AnomaliesTabProps {
  run: RunDetail
  artifacts?: Artifact[]
}

export function AnomaliesTab({ run, artifacts }: AnomaliesTabProps) {
  const anomalies = (run.summary?.anomalies as string[] | undefined) ?? []
  const anomalyArtifact = artifacts?.find(
    (a) => a.kind === "report" && a.name.toLowerCase().includes("anomalies")
  )

  const hasAnomalies = anomalies.length > 0 || Boolean(anomalyArtifact)

  if (!hasAnomalies) {
    return (
      <div className="flex flex-col items-center justify-center p-12 text-center border border-dashed rounded-lg bg-card/40">
        <CheckCircle2 className="h-8 w-8 text-emerald-500 mb-2" />
        <div className="text-sm font-medium">No Anomalies Flagged</div>
        <div className="text-xs text-muted-foreground mt-1 max-w-sm">
          Discriminator gap, gradient norms, and loss ratios stayed within safe bounds throughout all training epochs.
        </div>
      </div>
    )
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between pb-1">
        <div className="flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 text-amber-500" />
          <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
            Training Health & Anomalies Log
          </span>
        </div>
        <Badge variant="outline" className="border-amber-500/50 text-amber-500 text-xs font-mono">
          {anomalies.length} Flagged Event{anomalies.length !== 1 ? "s" : ""}
        </Badge>
      </div>

      <div className="flex flex-col gap-2.5">
        {anomalies.map((item, idx) => (
          <div
            key={idx}
            className="flex items-start gap-3 rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 text-xs"
          >
            <AlertCircle className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
            <div className="flex flex-col gap-1">
              <span className="font-mono text-foreground font-medium">{item}</span>
              <span className="text-muted-foreground text-[11px]">
                Recorded during evaluation cycle. Check discriminator loss curves and sample scrubbers at this epoch.
              </span>
            </div>
          </div>
        ))}
      </div>

      {anomalyArtifact && (
        <div className="mt-2 text-xs text-muted-foreground font-mono">
          Artifact log reference:{" "}
          <a
            href={anomalyArtifact.url}
            target="_blank"
            rel="noreferrer"
            className="text-primary hover:underline"
          >
            {anomalyArtifact.name}
          </a>
        </div>
      )}
    </div>
  )
}

