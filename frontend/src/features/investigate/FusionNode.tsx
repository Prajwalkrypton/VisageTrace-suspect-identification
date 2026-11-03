import { motion } from "motion/react";
import type { Fusion } from "@/api/types";

interface FusionNodeProps {
  fusion?: Fusion | null;
  revealed: boolean;
  reducedMotion?: boolean;
  isSingleInput?: boolean;
}

export function FusionNode({
  fusion,
  revealed,
  reducedMotion,
  isSingleInput,
}: FusionNodeProps) {
  if (isSingleInput) {
    return (
      <div className="flex flex-col items-center justify-center rounded-lg border border-border/60 bg-muted/20 p-3 h-[130px] w-[140px] text-center">
        <span className="text-xs font-semibold text-foreground">Single input</span>
        <span className="text-[10px] text-muted-foreground mt-1">Direct embedding</span>
      </div>
    );
  }

  if (!fusion || !revealed) {
    return (
      <div className="flex flex-col items-center justify-center rounded-lg border border-border/60 bg-muted/10 p-3 h-[130px] w-[140px] text-center">
        <span className="text-xs font-semibold text-muted-foreground">Fusion</span>
        <span className="font-mono text-[10px] text-muted-foreground/40 mt-1">···</span>
      </div>
    );
  }

  const hist = fusion.gate_hist ?? [];
  const maxHist = Math.max(...hist, 1);

  return (
    <div className="flex flex-col justify-between rounded-lg border border-border bg-card p-3 h-[130px] w-[140px]">
      <div className="flex flex-col gap-0.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold capitalize text-foreground">
            {fusion.method === "gate" ? "Learned gate" : fusion.method}
          </span>
          {fusion.alpha !== null && (
            <span className="font-mono text-[10px] tabular-nums text-muted-foreground">
              α={fusion.alpha.toFixed(2)}
            </span>
          )}
        </div>
        {fusion.score_weights && (
          <div className="flex items-center gap-1.5 font-mono text-[10px] text-muted-foreground">
            <span>S: {fusion.score_weights.sketch?.toFixed(2) ?? "—"}</span>
            <span>C: {fusion.score_weights.cctv?.toFixed(2) ?? "—"}</span>
          </div>
        )}
      </div>

      {/* 10-bar mini histogram of fusion.gate_hist */}
      {hist.length > 0 ? (
        <div className="flex flex-col gap-1">
          <div className="flex h-10 items-end gap-1 px-0.5">
            {hist.map((val, idx) => {
              const heightPct = Math.round((val / maxHist) * 100);
              return (
                <div
                  key={idx}
                  className="flex-1 flex flex-col justify-end h-full"
                  title={`Bin ${idx}: ${val}`}
                >
                  <motion.div
                    initial={reducedMotion ? { height: `${heightPct}%` } : { height: 0 }}
                    animate={{ height: `${heightPct}%` }}
                    transition={
                      reducedMotion
                        ? { duration: 0 }
                        : {
                            duration: 0.45,
                            delay: idx * 0.02,
                            ease: [0.2, 0.8, 0.2, 1],
                          }
                    }
                    className="w-full rounded-t-sm bg-[hsl(var(--chart-1))]"
                  />
                </div>
              );
            })}
          </div>
          <span className="text-center font-mono text-[9px] text-muted-foreground/60">
            Gate distribution
          </span>
        </div>
      ) : (
        <div className="flex flex-1 items-center justify-center">
          <span className="text-[10px] text-muted-foreground">Weighted combine</span>
        </div>
      )}
    </div>
  );
}
