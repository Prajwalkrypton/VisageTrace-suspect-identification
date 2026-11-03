import { useParams } from "react-router-dom"
import { PageHeader } from "@/components/layout/PageHeader"
import { TrainingDashboard } from "./TrainingDashboard"

export function RunDetailPage() {
  const { runId } = useParams<{ runId: string }>()

  return (
    <div className="flex flex-col flex-1 h-full gap-4">
      <PageHeader
        title="Training Telemetry"
        description="Loss curves, identity metrics, sample scrubbers, and run artifacts"
      />
      <TrainingDashboard runId={runId} />
    </div>
  )
}
