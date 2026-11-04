import type { Branch } from "@/api/types";
import { cn } from "@/lib/utils";

interface QualityStripProps {
  sketchBranch?: Branch | null;
  cctvBranch?: Branch | null;
  timings?: Record<string, number> | null;
  revealed: boolean;
}

function MiniBar({ value }: { value: number }) {
  // 5 segments representation (▮▮▮▮▯)
  const segments = [0.2, 0.4, 0.6, 0.8, 1.0];
  return (
    <div className="inline-flex items-center gap-0.5">
      {segments.map((thresh, idx) => (
        <span
          key={idx}
          className={cn(
            "h-2.5 w-1 rounded-[1px]",
            value >= thresh ? "bg-primary" : "bg-muted"
          )}
        />
      ))}
    </div>
  );
}

export function QualityStrip({
  sketchBranch,
  cctvBranch,
  timings,
  revealed,
}: QualityStripProps) {
  if (!revealed) return null;

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-card/60 p-2.5 text-xs text-muted-foreground">
      {/* Quality scores */}
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <div className="flex items-center gap-4">
          <span className="font-semibold uppercase text-[10px] tracking-wider text-muted-foreground/80">
            Quality
          </span>

          {sketchBranch?.available ? (
            <div className="flex items-center gap-1.5 font-mono text-[11px]">
              <span className="text-muted-foreground">Sketch:</span>
              <MiniBar value={sketchBranch.quality_score} />
              <span className="tabular-nums text-foreground">
                {sketchBranch.quality_score.toFixed(2)}
              </span>
            </div>
          ) : (
            <span className="font-mono text-[10px] text-muted-foreground/60">
              Sketch: n/a
            </span>
          )}

          {cctvBranch?.available ? (
            <div className="flex items-center gap-1.5 font-mono text-[11px]">
              <span className="text-muted-foreground">CCTV:</span>
              <MiniBar value={cctvBranch.quality_score} />
              <span className="tabular-nums text-foreground">
                {cctvBranch.quality_score.toFixed(2)}
              </span>
            </div>
          ) : (
            <span className="font-mono text-[10px] text-muted-foreground/60">
              CCTV: n/a
            </span>
          )}
        </div>

        {/* Timings */}
        {timings && (
          <div className="flex items-center gap-2 font-mono text-[11px] text-muted-foreground ml-auto">
            <span>
              sketch{" "}
              <strong className="text-foreground">
                {timings["sketch_branch"]?.toFixed(0) ?? "—"} ms
              </strong>
            </span>
            <span>·</span>
            <span>
              cctv{" "}
              <strong className="text-foreground">
                {timings["cctv_branch"]?.toFixed(0) ?? "—"} ms
              </strong>
            </span>
            <span>·</span>
            <span>
              search{" "}
              <strong className="text-foreground">
                {timings["search"]?.toFixed(0) ?? "—"} ms
              </strong>
            </span>
            <span>·</span>
            <span>
              total{" "}
              <strong className="text-foreground">
                {timings["total"]?.toFixed(0) ?? "—"} ms
              </strong>
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
