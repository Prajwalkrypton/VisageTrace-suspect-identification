import { Fragment } from "react";
import type { Stage, StageKey } from "@/api/types";
import { LANES, type Lane as LaneType } from "./revealSchedule";
import { StageTile } from "./StageTile";
import { Connector } from "./Connector";

interface LaneProps {
  lane: LaneType;
  stages: Stage[];
  revealedKeys: Set<string>;
  stepDurations: Map<string, number>;
  isProcessing: boolean;
  notProvided?: boolean;
  errorStageKey?: StageKey | null;
  localInputUrl?: string | null;
  reducedMotion?: boolean;
}

const STAGE_LABELS: Record<StageKey, string> = {
  sketch_input: "Input",
  sketch_aligned: "Aligned",
  sketch_photo: "GAN 1.0 (Photo)",
  cctv_input: "Input",
  cctv_enhanced: "GFPGAN",
  cctv_occlusion_mask: "Mask",
  cctv_restored: "GAN 2.0 (Restored)",
};

export function Lane({
  lane,
  stages,
  revealedKeys,
  stepDurations,
  isProcessing,
  notProvided,
  errorStageKey,
  localInputUrl,
  reducedMotion,
}: LaneProps) {
  const stageKeys = LANES[lane];
  const stageMap = new Map<StageKey, Stage>(stages.map((s) => [s.key, s]));

  return (
    <div className="flex flex-col gap-2">
      {/* Small caps muted lane label */}
      <div className="flex items-center gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground/80">
          {lane === "sketch" ? "Sketch Lane" : "CCTV Lane"}
        </span>
        {notProvided && (
          <span className="text-[10px] text-muted-foreground/50 font-normal">
            (not provided)
          </span>
        )}
      </div>

      {/* Row of tiles and connectors */}
      <div className="flex items-center">
        {stageKeys.map((key, idx) => {
          const stage = stageMap.get(key);
          const isRevealed = revealedKeys.has(key);
          const duration = stepDurations.get(key) ?? 300;
          const isFirst = idx === 0;
          const prevKey = idx > 0 ? stageKeys[idx - 1] : null;
          const isConnectorRevealed = prevKey ? revealedKeys.has(prevKey) : false;

          return (
            <Fragment key={key}>
              {/* Connector from previous tile */}
              {idx > 0 && (
                <Connector
                  isProcessing={isProcessing}
                  isRevealed={isConnectorRevealed}
                  reducedMotion={reducedMotion}
                />
              )}

              <StageTile
                stageKey={key}
                label={STAGE_LABELS[key]}
                imageUrl={stage?.image_url}
                ms={stage?.ms}
                revealed={isRevealed}
                durationMs={duration}
                isProcessing={isProcessing}
                notProvided={notProvided}
                hasError={errorStageKey === key}
                localPreviewUrl={isFirst ? localInputUrl : null}
                reducedMotion={reducedMotion}
              />
            </Fragment>
          );
        })}
      </div>
    </div>
  );
}
