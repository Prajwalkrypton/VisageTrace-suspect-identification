import { useParams, useNavigate } from "react-router-dom"
import { useEvalReport } from "@/api/hooks"
import { PageHeader } from "@/components/layout/PageHeader"
import { ReportPicker } from "./ReportPicker"
import { SystemsTable } from "./SystemsTable"
import { CmcChart } from "./CmcChart"
import { RocChart } from "./RocChart"
import { CellHeatmap } from "./CellHeatmap"
import { AblationChart } from "./AblationChart"
import { ReliabilityChart } from "./ReliabilityChart"
import { NotesList } from "./NotesList"
import { Skeleton } from "@/components/ui/skeleton"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { AlertCircle } from "lucide-react"

interface AblationItem {
  row: string
  description?: string
  rank1?: number
  rank3?: number
  auc?: number
}

interface CalibrationPayload {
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

interface SignificancePayload {
  a: string
  b: string
  a_only: number
  b_only: number
  p_value: number
}

export function EvaluationPage() {
  const { name } = useParams<{ name?: string }>()
  const navigate = useNavigate()
  const activeReportName = name || "val_final"

  const { data: report, isLoading, error } = useEvalReport(activeReportName)

  const handleSelectReport = (reportName: string) => {
    navigate(`/evaluation/${reportName}`)
  }

  if (isLoading) {
    return (
      <div className="flex flex-col gap-6 p-4">
        <Skeleton className="h-10 w-full" />
        <Skeleton className="h-64 w-full" />
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <Skeleton className="h-72 w-full" />
          <Skeleton className="h-72 w-full" />
        </div>
      </div>
    )
  }

  if (error || !report) {
    return (
      <div className="flex flex-col flex-1 h-full gap-4">
        <PageHeader
          title="Evaluation Benchmarks"
          description="CMC curves, ROC analysis, degradation heatmaps, and ablation comparisons"
        />
        <div className="flex flex-col items-center justify-center p-12 text-center">
          <div className="text-sm font-medium text-destructive">
            Failed to Load Benchmark Report
          </div>
          <div className="text-xs text-muted-foreground mt-1">
            Unable to retrieve report payload for &quot;{activeReportName}&quot;.
          </div>
        </div>
      </div>
    )
  }

  const payload = report.payload ?? {}
  const note = String(payload.note ?? "")
  const isMock = note.toUpperCase().includes("MOCK")
  const split = String(payload.split ?? "")
  const modelVersion = String(payload.model_version ?? "")
  const systems = (payload.systems as Record<string, Record<string, unknown>>) ?? {}
  const perCellRank1 = (payload.per_cell_rank1 as Record<string, Record<string, number>>) ?? {}
  const detectionRate = (payload.detection_rate as Record<string, number>) ?? undefined
  const ablations = (payload.ablations as AblationItem[]) ?? []
  const calibration = (payload.calibration as CalibrationPayload) ?? undefined
  const ci = (payload.ci as Record<string, { rank1?: [number, number]; rank3?: [number, number] }>) ?? undefined
  const significance = (payload.significance as SignificancePayload[]) ?? undefined
  const notes = (payload.notes as string[]) ?? []

  return (
    <div className="flex flex-col flex-1 h-full gap-6">
      <PageHeader
        title="Evaluation Benchmarks"
        description="Comprehensive forensic face identification & verification metrics across 8 CCTV degradation cells"
      />

      {/* Top Toolbar: ReportPicker */}
      <ReportPicker
        currentReport={activeReportName}
        onSelectReport={handleSelectReport}
        split={split}
        modelVersion={modelVersion}
      />

      {/* MOCK Banner per spec */}
      {isMock && (
        <Alert variant="default" className="border-amber-500/40 bg-amber-500/10 text-amber-500">
          <AlertCircle className="h-4 w-4" />
          <AlertTitle className="text-xs font-semibold uppercase tracking-wider">
            Synthetic Benchmark Fixture Notice
          </AlertTitle>
          <AlertDescription className="text-xs text-foreground/80 mt-1">
            {note} Real evaluation metrics will be updated upon final training run completion.
          </AlertDescription>
        </Alert>
      )}

      {/* Main Systems Performance Table */}
      <div className="flex flex-col gap-2">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
            Systems Benchmark Matrix
          </span>
          <span className="text-[11px] text-muted-foreground font-mono">
            Optimal values highlighted in bold
          </span>
        </div>
        <SystemsTable
          systems={systems}
          ci={ci}
          significance={significance}
        />
      </div>

      {/* CMC and ROC Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <CmcChart systems={systems} />
        <RocChart systems={systems} />
      </div>

      {/* Per-Cell 4x2 Degradation Heatmap */}
      <CellHeatmap
        perCellRank1={perCellRank1}
        detectionRate={detectionRate}
      />

      {/* Ablation and Calibration Diagrams */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <AblationChart ablations={ablations} />
        <ReliabilityChart calibration={calibration} />
      </div>

      {/* Methodological Notes */}
      <NotesList notes={notes} />
    </div>
  )
}
