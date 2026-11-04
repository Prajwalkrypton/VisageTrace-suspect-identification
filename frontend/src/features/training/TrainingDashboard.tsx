import { useState } from "react"
import { useNavigate } from "react-router-dom"
import {
  useRuns,
  useRun,
  useRunSeries,
  useRunArtifacts,
} from "@/api/hooks"
import { RunPicker } from "./RunPicker"
import { HyperparameterStrip } from "./HyperparameterStrip"
import { KpiTiles } from "./KpiTiles"
import { MetricChart } from "./MetricChart"
import { SampleScrubber } from "./SampleScrubber"
import { PlotGallery } from "./PlotGallery"
import { AnomaliesTab } from "./AnomaliesTab"
import { ConfigTab } from "./ConfigTab"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Skeleton } from "@/components/ui/skeleton"
import { formatRelativeTime } from "@/lib/format"
import { Clock, Calendar } from "lucide-react"

interface TrainingDashboardProps {
  runId?: string
}

export function TrainingDashboard({ runId: initialRunId }: TrainingDashboardProps) {
  const navigate = useNavigate()
  const { data: runs, isLoading: isRunsLoading } = useRuns()

  // Select active run ID: either prop, or first available from runs
  const activeRunId = initialRunId ?? runs?.[0]?.run_id

  const { data: run } = useRun(activeRunId)
  const { data: epochSeriesData } = useRunSeries(activeRunId, "epoch")
  const { data: stepSeriesData } = useRunSeries(activeRunId, "step")
  const { data: artifactsData } = useRunArtifacts(activeRunId)

  const [activeTab, setActiveTab] = useState("overview")

  const handleSelectRun = (newRunId: string) => {
    navigate(`/training/${newRunId}`)
  }

  if (isRunsLoading || (activeRunId && !run)) {
    return (
      <div className="flex flex-col gap-6 p-4">
        <Skeleton className="h-10 w-full" />
        <Skeleton className="h-28 w-full" />
        <Skeleton className="h-96 w-full" />
      </div>
    )
  }

  if (!runs || runs.length === 0 || !run) {
    return (
      <div className="flex flex-col items-center justify-center p-12 text-center">
        <div className="text-sm font-medium">No Training Runs Found</div>
        <div className="text-xs text-muted-foreground mt-1">
          Make sure your training pipeline has logged runs or MSW is active.
        </div>
      </div>
    )
  }

  const epochSeries = epochSeriesData?.series ?? {}
  const stepSeries = stepSeriesData?.series ?? {}
  const artifacts = artifactsData ?? []

  const isM3 =
    run.phase?.toUpperCase().includes("M3") ||
    run.run_id.includes("M3") ||
    Boolean(epochSeries.val_mask_iou)

  return (
    <div className="flex flex-col gap-5">
      {/* Top Bar: RunPicker + Metadata */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-border pb-3">
        <div className="flex items-center gap-3 flex-wrap">
          <RunPicker
            runs={runs}
            selectedRunId={run.run_id}
            onSelectRun={handleSelectRun}
          />
          {run.started_at && (
            <div className="flex items-center gap-1.5 text-xs text-muted-foreground font-mono">
              <Calendar className="h-3.5 w-3.5" />
              <span>Started {formatRelativeTime(run.started_at)}</span>
            </div>
          )}
        </div>

        {run.best_epoch != null && (
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground font-mono">
            <Clock className="h-3.5 w-3.5 text-primary" />
            <span>
              Best Checkpoint:{" "}
              <strong className="text-foreground">Epoch {run.best_epoch}</strong>
            </span>
          </div>
        )}
      </div>

      {/* Hyperparameter Strip */}
      <HyperparameterStrip run={run} />

      {/* KPI Tiles */}
      <KpiTiles run={run} epochSeries={epochSeries} />

      {/* 10-Tab Navigation and Dashboards */}
      <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
        <div className="overflow-x-auto pb-1">
          <TabsList className="bg-muted/50 p-1 flex w-max">
            <TabsTrigger value="overview" className="text-xs">Overview</TabsTrigger>
            <TabsTrigger value="generator" className="text-xs">Generator</TabsTrigger>
            <TabsTrigger value="discriminator" className="text-xs">Discriminator</TabsTrigger>
            <TabsTrigger value="quality" className="text-xs">Quality</TabsTrigger>
            <TabsTrigger value="verification" className="text-xs">Verification</TabsTrigger>
            {isM3 && (
              <TabsTrigger value="mask" className="text-xs">Mask</TabsTrigger>
            )}
            <TabsTrigger value="samples" className="text-xs">Samples</TabsTrigger>
            <TabsTrigger value="plots" className="text-xs">Plots</TabsTrigger>
            <TabsTrigger value="anomalies" className="text-xs">Anomalies</TabsTrigger>
            <TabsTrigger value="config" className="text-xs">Config</TabsTrigger>
          </TabsList>
        </div>

        {/* Tab 1: Overview */}
        <TabsContent value="overview" className="flex flex-col gap-4 mt-4">
          <MetricChart
            title="Identification Rank-1 & Rank-3 Accuracy"
            xLabel="Epoch"
            yLabel="Accuracy"
            series={[
              { name: "train_rank1", label: "Train Rank-1", points: epochSeries.train_rank1 },
              { name: "val_rank1", label: "Val Rank-1", points: epochSeries.val_rank1 },
              { name: "val_rank3", label: "Val Rank-3", points: epochSeries.val_rank3 },
            ]}
          />
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <MetricChart
              title="Identity Cosine Distance (SphereFace2)"
              xLabel="Epoch"
              yLabel="Cosine Sim"
              series={[
                { name: "val_id_cos", label: "Val Identity Cosine", points: epochSeries.val_id_cos },
              ]}
            />
            <MetricChart
              title="Total Generator Loss (g_total)"
              xLabel="Step"
              yLabel="Loss"
              allowSmoothing
              allowLogY
              series={[
                { name: "g_total", label: "g_total", points: stepSeries.g_total },
              ]}
            />
          </div>
        </TabsContent>

        {/* Tab 2: Generator */}
        <TabsContent value="generator" className="flex flex-col gap-4 mt-4">
          <MetricChart
            title="Generator Losses & Loss Weights"
            xLabel="Step"
            yLabel="Loss Component"
            secondaryYLabel="Loss Weight"
            allowSmoothing
            allowLogY
            height={320}
            series={[
              { name: "g_adv", label: "g_adv", points: stepSeries.g_adv },
              { name: "g_l1", label: "g_l1", points: stepSeries.g_l1 },
              { name: "g_vgg", label: "g_vgg", points: stepSeries.g_vgg },
              { name: "g_id", label: "g_id", points: stepSeries.g_id },
              { name: "g_nce", label: "g_nce", points: stepSeries.g_nce },
              { name: "g_mask", label: "g_mask", points: stepSeries.g_mask },
              { name: "w_id", label: "w_id (weight)", points: stepSeries.w_id, yAxisId: "right" },
              { name: "w_nce", label: "w_nce (weight)", points: stepSeries.w_nce, yAxisId: "right" },
            ]}
          />
        </TabsContent>

        {/* Tab 3: Discriminator */}
        <TabsContent value="discriminator" className="flex flex-col gap-4 mt-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <MetricChart
              title="Discriminator Adversarial Losses"
              xLabel="Step"
              yLabel="Loss"
              allowSmoothing
              allowLogY
              series={[
                { name: "d_total", label: "d_total", points: stepSeries.d_total },
                { name: "d_real", label: "d_real", points: stepSeries.d_real },
                { name: "d_fake", label: "d_fake", points: stepSeries.d_fake },
              ]}
            />
            <MetricChart
              title="D(Real) vs D(Fake) Prediction Means"
              xLabel="Step"
              yLabel="Mean Probability"
              allowSmoothing
              warningBand={{
                min: 0.85,
                max: 1.0,
                label: "0.85 Overconfidence Gap",
              }}
              series={[
                { name: "d_real_mean", label: "D(real) mean", points: stepSeries.d_real_mean },
                { name: "d_fake_mean", label: "D(fake) mean", points: stepSeries.d_fake_mean },
              ]}
            />
          </div>
        </TabsContent>

        {/* Tab 4: Quality */}
        <TabsContent value="quality" className="flex flex-col gap-4 mt-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <MetricChart
              title="Structural & Perceptual Quality"
              xLabel="Epoch"
              yLabel="Metric Score"
              series={[
                { name: "val_ssim", label: "Val SSIM", points: epochSeries.val_ssim },
                { name: "val_lpips", label: "Val LPIPS (lower is better)", points: epochSeries.val_lpips },
              ]}
            />
            <MetricChart
              title="Peak Signal-to-Noise Ratio (PSNR)"
              xLabel="Epoch"
              yLabel="dB"
              series={[
                { name: "val_psnr", label: "Val PSNR (dB)", points: epochSeries.val_psnr },
              ]}
            />
          </div>
        </TabsContent>

        {/* Tab 5: Verification */}
        <TabsContent value="verification" className="flex flex-col gap-4 mt-4">
          <MetricChart
            title="Forensic Verification & ROC Metrics"
            xLabel="Epoch"
            yLabel="Score"
            height={300}
            series={[
              { name: "val_auc", label: "Val AUC", points: epochSeries.val_auc },
              { name: "val_ap", label: "Val Average Precision", points: epochSeries.val_ap },
              { name: "val_f1", label: "Val F1 Score", points: epochSeries.val_f1 },
              { name: "val_precision", label: "Val Precision", points: epochSeries.val_precision },
              { name: "val_recall", label: "Val Recall", points: epochSeries.val_recall },
              { name: "val_accuracy", label: "Val Balanced Accuracy", points: epochSeries.val_accuracy },
            ]}
          />
        </TabsContent>

        {/* Tab 6: Mask (GAN 2.0 / M3 only) */}
        {isM3 && (
          <TabsContent value="mask" className="flex flex-col gap-4 mt-4">
            <MetricChart
              title="De-Occlusion Mask Segmentation Metrics"
              xLabel="Epoch"
              yLabel="Score"
              height={300}
              series={[
                { name: "val_mask_iou", label: "Val Mask IoU", points: epochSeries.val_mask_iou },
                { name: "val_mask_dice", label: "Val Mask Dice", points: epochSeries.val_mask_dice },
                { name: "val_mask_f1", label: "Val Mask F1", points: epochSeries.val_mask_f1 },
              ]}
            />
          </TabsContent>
        )}

        {/* Tab 7: Samples */}
        <TabsContent value="samples" className="mt-4">
          <SampleScrubber artifacts={artifacts} />
        </TabsContent>

        {/* Tab 8: Plots */}
        <TabsContent value="plots" className="mt-4">
          <PlotGallery artifacts={artifacts} />
        </TabsContent>

        {/* Tab 9: Anomalies */}
        <TabsContent value="anomalies" className="mt-4">
          <AnomaliesTab run={run} artifacts={artifacts} />
        </TabsContent>

        {/* Tab 10: Config */}
        <TabsContent value="config" className="mt-4">
          <ConfigTab run={run} />
        </TabsContent>
      </Tabs>
    </div>
  )
}
