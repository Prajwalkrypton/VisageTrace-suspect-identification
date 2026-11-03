import { cn } from "@/lib/utils";

interface ConnectorProps {
  isProcessing: boolean;
  isRevealed: boolean;
  reducedMotion?: boolean;
  className?: string;
}

export function Connector({
  isProcessing,
  isRevealed,
  reducedMotion,
  className,
}: ConnectorProps) {
  const isAnimated = isProcessing && !isRevealed && !reducedMotion;

  return (
    <div className={cn("flex items-center justify-center shrink-0 w-8", className)}>
      <svg className="h-4 w-full overflow-visible" viewBox="0 0 32 16" fill="none">
        <line
          x1="0"
          y1="8"
          x2="32"
          y2="8"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeDasharray={isAnimated ? "4 4" : undefined}
          className={cn(
            "transition-colors",
            isRevealed
              ? "text-primary"
              : isAnimated
              ? "text-primary/70 [animation:vt-dashflow_1.2s_linear_infinite]"
              : "text-border"
          )}
        />
      </svg>
    </div>
  );
}

// Add CSS keyframe for dashflow if needed
