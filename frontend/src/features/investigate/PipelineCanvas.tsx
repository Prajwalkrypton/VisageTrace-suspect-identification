import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ErrorAlert } from "@/components/feedback/ErrorAlert";
import { EmptyState } from "@/components/feedback/EmptyState";
import { GitMerge } from "lucide-react";
import type { IdentifyResponse, StageKey } from "@/api/types";
import type { ApiError } from "@/api/client";
import { usePipelineAnimation } from "./usePipelineAnimation";
import { Lane } from "./Lane";
import { FusionNode } from "./FusionNode";
import { SearchNode } from "./SearchNode";
import { QualityStrip } from "./QualityStrip";
import { Connector } from "./Connector";

interface PipelineCanvasProps {
  response: IdentifyResponse | null;
  isPending: boolean;
  error: ApiError | null;
  sketchPreviewUrl?: string | null;
  cctvPreviewUrl?: string | null;
  hasSketchInput?: boolean;
  hasCctvInput?: boolean;
}

export function PipelineCanvas({
  response,
  isPending,
  error,
  sketchPreviewUrl,
  cctvPreviewUrl,
  hasSketchInput = true,
  hasCctvInput = true,
}: PipelineCanvasProps) {
  const { revealed, phase, stepDurations, replay, reducedMotion } =
    usePipelineAnimation(response, isPending);

  // Error stage detection (e.g. 422 no_face_detected)
  let errorStageKey: StageKey | null = null;
  if (error?.error?.error === "no_face_detected") {
    // If CCTV failed detection, highlight cctv_input
    errorStageKey = "cctv_input";
  }

  const isRevealingOrDone = phase === "revealing" || phase === "done";
  const stages = response?.stages ?? [];

  // Single input detection
  const isSingleInput =
    (!hasSketchInput && hasCctvInput) ||
    (hasSketchInput && !hasCctvInput) ||
    response?.fusion?.method === "sketch_only" ||
    response?.fusion?.method === "cctv_only";

  const isSketchProvided = hasSketchInput || (response?.sketch?.available ?? false);
  const isCctvProvided = hasCctvInput || (response?.cctv?.available ?? false);

  if (!response && !isPending && !error && !sketchPreviewUrl && !cctvPreviewUrl) {
    return (
      <EmptyState
        icon={GitMerge}
        title="Pipeline idle"
        description="Run an identification to see synthesis, enhancement, and fusion in real-time."
      />
    );
  }

  return (
    <div className="flex flex-col gap-6 flex-1 min-w-0">
      {/* Top canvas controls bar */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs text-muted-foreground uppercase tracking-wider">
            {phase === "processing"
              ? "Synthesizing & searching…"
              : phase === "revealing"
              ? "Revealing pipeline…"
              : phase === "done"
              ? "Synthesis complete"
              : error
              ? "Execution interrupted"
              : "Ready"}
          </span>
        </div>

        {phase === "done" && (
          <Button
            size="sm"
            variant="outline"
            className="h-7 gap-1 px-2.5 text-xs"
            onClick={replay}
          >
            <RotateCcw className="h-3 w-3" />
            Replay
          </Button>
        )}
      </div>

      {/* Main lanes layout with horizontal convergence */}
      <div className="flex items-center gap-2 overflow-x-auto pb-4 pt-1">
        {/* Left: Dual parallel lanes */}
        <div className="flex flex-col gap-6 shrink-0">
          <Lane
            lane="sketch"
            stages={stages}
            revealedKeys={revealed}
            stepDurations={stepDurations}
            isProcessing={phase === "processing"}
            notProvided={!isSketchProvided}
            errorStageKey={errorStageKey}
            localInputUrl={sketchPreviewUrl}
            reducedMotion={reducedMotion}
          />
          <Lane
            lane="cctv"
            stages={stages}
            revealedKeys={revealed}
            stepDurations={stepDurations}
            isProcessing={phase === "processing"}
            notProvided={!isCctvProvided}
            errorStageKey={errorStageKey}
            localInputUrl={cctvPreviewUrl}
            reducedMotion={reducedMotion}
          />
        </div>

        {/* Mid-connector joining lanes to Fusion node */}
        <div className="flex flex-col items-center justify-center shrink-0 w-8">
          <Connector
            isProcessing={phase === "processing"}
            isRevealed={revealed.has("fusion")}
            reducedMotion={reducedMotion}
          />
        </div>

        {/* Fusion Node */}
        <div className="shrink-0">
          <FusionNode
            fusion={response?.fusion}
            revealed={revealed.has("fusion")}
            reducedMotion={reducedMotion}
            isSingleInput={isSingleInput}
          />
        </div>

        {/* Connector from Fusion to Search node */}
        <div className="flex items-center justify-center shrink-0 w-8">
          <Connector
            isProcessing={phase === "processing"}
            isRevealed={revealed.has("search")}
            reducedMotion={reducedMotion}
          />
        </div>

        {/* Search Node */}
        <div className="shrink-0">
          <SearchNode
            searchMs={response?.timings_ms["search"]}
            revealed={revealed.has("search")}
          />
        </div>
      </div>

      {/* Quality Strip & Timings Footer */}
      <QualityStrip
        sketchBranch={response?.sketch}
        cctvBranch={response?.cctv}
        timings={response?.timings_ms}
        revealed={isRevealingOrDone}
      />

      {/* Error alert if any */}
      {error && (
        <div className="mt-2">
          <ErrorAlert error={error.error} />
        </div>
      )}
    </div>
  );
}
