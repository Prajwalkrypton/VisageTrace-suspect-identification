import { useEffect, useState } from "react";
import { useMotionValue, animate } from "motion/react";
import { Check, HelpCircle, X, Columns2 } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { mediaUrl } from "@/api/client";
import { REGIONS, type Match } from "@/api/types";
import { cn } from "@/lib/utils";

interface MatchCardProps {
  match: Match;
  threshold: number;
  onFeedback: (subjectId: number, label: -1 | 0 | 1) => void;
  onCompare: (match: Match) => void;
  isPendingFeedback?: boolean;
  reducedMotion?: boolean;
  durationMs?: number;
}

function CountUp({
  to,
  duration,
  reducedMotion,
}: {
  to: number;
  duration: number;
  reducedMotion?: boolean;
}) {
  const [val, setVal] = useState(reducedMotion ? to : 0);
  const count = useMotionValue(0);

  useEffect(() => {
    if (reducedMotion) {
      setVal(to);
      return;
    }
    const controls = animate(count, to, {
      duration: duration / 1000,
      ease: [0.2, 0.8, 0.2, 1],
      onUpdate: (latest) => setVal(Math.round(latest)),
    });
    return () => controls.stop();
  }, [count, to, duration, reducedMotion]);

  return <>{val}%</>;
}

export function MatchCard({
  match,
  threshold,
  onFeedback,
  onCompare,
  isPendingFeedback = false,
  reducedMotion = false,
  durationMs = 320,
}: MatchCardProps) {
  const probPct = Math.round(match.probability * 100);

  return (
    <Card className="flex flex-col gap-3 p-3.5 bg-card border-border shadow-sm">
      {/* Top Header Row: Rank, Photo, Identity Info */}
      <div className="flex items-start gap-3">
        {/* Rank badge */}
        <div
          className={cn(
            "flex items-center justify-center font-mono font-bold tabular-nums shrink-0 rounded bg-muted/60 text-muted-foreground",
            match.rank === 1
              ? "h-9 w-9 text-base text-foreground font-black border border-primary/40 bg-primary/10"
              : "h-7 w-7 text-xs"
          )}
        >
          #{match.rank}
        </div>

        {/* 88px Gallery Photo */}
        <div className="relative h-[88px] w-[88px] shrink-0 overflow-hidden rounded-md border border-border bg-muted">
          <img
            src={mediaUrl(match.subject.photo_url)}
            alt={`Photo of ${match.subject.display_name}`}
            className="h-full w-full object-cover"
            loading="lazy"
          />
        </div>

        {/* Identity Details */}
        <div className="flex min-w-0 flex-1 flex-col justify-between self-stretch">
          <div className="flex flex-col gap-0.5">
            <span className="truncate text-sm font-semibold text-foreground leading-tight">
              {match.subject.display_name}
            </span>
            <span className="font-mono text-xs text-muted-foreground tabular-nums">
              {match.subject.subject_code}
            </span>
          </div>

          <div className="flex items-center gap-1.5 flex-wrap mt-auto">
            <Badge variant="outline" className="text-[10px] px-1.5 py-0 font-mono">
              {match.subject.split}
            </Badge>
            {match.subject.attributes?.sex && (
              <Badge variant="secondary" className="text-[10px] px-1.5 py-0 uppercase">
                {match.subject.attributes.sex}
              </Badge>
            )}
          </div>
        </div>
      </div>

      {/* Metrics Row: Probability Hero & Threshold Badge */}
      <div className="flex items-baseline justify-between pt-1">
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-2xl font-bold tabular-nums text-foreground tracking-tight">
            <CountUp
              to={probPct}
              duration={durationMs}
              reducedMotion={reducedMotion}
            />
          </span>
          <span className="text-[11px] font-medium text-muted-foreground">confidence</span>
        </div>

        <Badge
          className={cn(
            "text-[10px] px-2 py-0.5 font-medium border-0",
            match.above_threshold
              ? "bg-[hsl(var(--match))] text-zinc-950 font-semibold hover:bg-[hsl(var(--match))]"
              : "bg-[hsl(var(--caution))] text-zinc-950 font-semibold hover:bg-[hsl(var(--caution))]"
          )}
        >
          {match.above_threshold ? "Above threshold" : "Below threshold"}
        </Badge>
      </div>

      {/* Cosine Bar with Threshold Tick */}
      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between text-[11px] text-muted-foreground">
          <span>Cosine similarity</span>
          <span className="font-mono font-medium text-foreground tabular-nums">
            {match.cosine.toFixed(3)}
          </span>
        </div>
        <div className="relative h-2 w-full overflow-hidden rounded-full bg-muted">
          {/* Active cosine bar */}
          <div
            className="absolute inset-y-0 left-0 rounded-full bg-primary transition-all duration-300"
            style={{ width: `${Math.min(100, Math.max(0, match.cosine * 100))}%` }}
          />
          {/* Threshold tick */}
          <div
            className="absolute inset-y-0 w-0.5 bg-[hsl(var(--caution))] z-10"
            style={{ left: `${Math.min(100, Math.max(0, threshold * 100))}%` }}
            title={`Threshold: ${threshold.toFixed(3)}`}
          />
        </div>
        <div className="flex justify-between text-[9px] font-mono text-muted-foreground/60">
          <span>0.0</span>
          <span style={{ marginLeft: `${threshold * 100 - 5}%` }}>
            thr {threshold.toFixed(2)}
          </span>
          <span>1.0</span>
        </div>
      </div>

      {/* 5 Region Scores */}
      <div className="flex flex-col gap-1 rounded bg-muted/20 p-2 border border-border/40">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
          Region similarity
        </span>
        <div className="grid grid-cols-1 gap-1 pt-0.5">
          {REGIONS.map((region) => {
            const score = match.region_scores[region] ?? 0;
            return (
              <div key={region} className="flex items-center gap-2">
                <span className="w-12 text-[10px] capitalize text-muted-foreground">
                  {region}
                </span>
                <div className="relative h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                  <div
                    className="absolute inset-y-0 left-0 rounded-full bg-primary/70"
                    style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }}
                  />
                </div>
                <span className="w-9 text-right font-mono text-[10px] tabular-nums text-foreground">
                  {score.toFixed(2)}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Action Footer: Feedback & Compare */}
      <div className="flex items-center justify-between pt-1 border-t border-border/60">
        {/* Feedback buttons */}
        <div className="flex items-center gap-1">
          <Button
            size="sm"
            variant="ghost"
            className="h-7 px-2 text-xs gap-1 text-[hsl(var(--match))] hover:text-[hsl(var(--match))] hover:bg-[hsl(var(--match))]/10"
            onClick={() => onFeedback(match.subject.id, 1)}
            disabled={isPendingFeedback}
            title="Mark as likely match"
          >
            <Check className="h-3.5 w-3.5" />
            Likely
          </Button>

          <Button
            size="sm"
            variant="ghost"
            className="h-7 px-2 text-xs gap-1 text-[hsl(var(--caution))] hover:text-[hsl(var(--caution))] hover:bg-[hsl(var(--caution))]/10"
            onClick={() => onFeedback(match.subject.id, 0)}
            disabled={isPendingFeedback}
            title="Unsure about match"
          >
            <HelpCircle className="h-3.5 w-3.5" />
            Unsure
          </Button>

          <Button
            size="sm"
            variant="ghost"
            className="h-7 px-2 text-xs gap-1 text-destructive hover:text-destructive hover:bg-destructive/10"
            onClick={() => onFeedback(match.subject.id, -1)}
            disabled={isPendingFeedback}
            title="Reject (not him)"
          >
            <X className="h-3.5 w-3.5" />
            Not him
          </Button>
        </div>

        {/* Compare button */}
        <Button
          size="sm"
          variant="outline"
          className="h-7 px-2.5 text-xs gap-1 border-border hover:bg-muted"
          onClick={() => onCompare(match)}
        >
          <Columns2 className="h-3.5 w-3.5 text-muted-foreground" />
          Compare
        </Button>
      </div>
    </Card>
  );
}
