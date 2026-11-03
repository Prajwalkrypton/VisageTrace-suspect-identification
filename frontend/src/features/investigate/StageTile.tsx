import { motion, AnimatePresence } from "motion/react";
import { cn } from "@/lib/utils";
import { mediaUrl } from "@/api/client";
import type { StageKey } from "@/api/types";

interface StageTileProps {
  stageKey: StageKey;
  label: string;
  imageUrl?: string | null;
  ms?: number;
  revealed: boolean;
  durationMs: number;
  isProcessing: boolean;
  notProvided?: boolean;
  hasError?: boolean;
  localPreviewUrl?: string | null;
  reducedMotion?: boolean;
}

export function StageTile({
  label,
  imageUrl,
  ms,
  revealed,
  durationMs,
  isProcessing,
  notProvided,
  hasError,
  localPreviewUrl,
  reducedMotion,
}: StageTileProps) {
  // Not provided placeholder tile
  if (notProvided) {
    return (
      <div className="flex flex-col items-center gap-1.5 w-[130px]">
        <div className="flex h-[130px] w-[130px] flex-col items-center justify-center rounded-lg border border-dashed border-border/60 bg-muted/10 text-center p-2">
          <span className="text-[11px] font-medium text-muted-foreground/60">
            Not provided
          </span>
        </div>
        <span className="text-[11px] font-medium text-muted-foreground/50 text-center">
          {label}
        </span>
      </div>
    );
  }

  const effectiveImage = revealed && imageUrl ? mediaUrl(imageUrl) : localPreviewUrl;
  const showScanline = isProcessing && !revealed && !reducedMotion;

  return (
    <div className="flex flex-col items-center gap-1.5 w-[130px]">
      <div
        className={cn(
          "relative h-[130px] w-[130px] overflow-hidden rounded-lg border bg-card/60 transition-colors",
          hasError
            ? "border-[hsl(var(--danger))] shadow-[0_0_12px_rgba(239,68,68,0.25)]"
            : revealed
            ? "border-border"
            : "border-border/60"
        )}
      >
        {/* Processing scanline animation */}
        {showScanline && (
          <div className="pointer-events-none absolute inset-0 z-20 overflow-hidden">
            <div className="vt-scanline h-full w-full bg-gradient-to-b from-transparent via-primary/20 to-transparent" />
          </div>
        )}

        {/* Revealed ms badge (mono, top-right) */}
        <AnimatePresence>
          {revealed && ms !== undefined && (
            <motion.span
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.15, delay: durationMs / 1000 }}
              className="absolute right-1.5 top-1.5 z-30 rounded bg-background/85 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-muted-foreground border border-border/40 backdrop-blur-sm"
            >
              {ms.toFixed(0)} ms
            </motion.span>
          )}
        </AnimatePresence>

        {/* Tile Content */}
        {revealed && effectiveImage ? (
          <motion.img
            src={effectiveImage}
            alt={label}
            initial={
              reducedMotion
                ? { opacity: 1 }
                : { opacity: 0, filter: "blur(6px)", scale: 0.98 }
            }
            animate={{ opacity: 1, filter: "blur(0px)", scale: 1 }}
            transition={
              reducedMotion
                ? { duration: 0 }
                : {
                    duration: durationMs / 1000,
                    ease: [0.2, 0.8, 0.2, 1],
                  }
            }
            className="h-full w-full object-cover"
          />
        ) : localPreviewUrl ? (
          <img
            src={localPreviewUrl}
            alt="Local preview"
            className="h-full w-full object-cover opacity-75"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center bg-muted/20">
            <span className="font-mono text-[10px] text-muted-foreground/40">···</span>
          </div>
        )}
      </div>

      {/* Label under the tile */}
      <span className="text-[11px] font-medium text-muted-foreground text-center line-clamp-2 px-1">
        {label}
      </span>
    </div>
  );
}
