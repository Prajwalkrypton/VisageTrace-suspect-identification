import { Skeleton } from "@/components/ui/skeleton"

export function TableSkeleton({ rows = 5, cols = 4 }: { rows?: number; cols?: number }) {
  return (
    <div className="w-full space-y-2 border border-border rounded-lg p-4 bg-card/40">
      <div className="flex gap-4 pb-2 border-b border-border">
        {Array.from({ length: cols }).map((_, i) => (
          <Skeleton key={`head-${i}`} className="h-4 flex-1 bg-muted/60" />
        ))}
      </div>
      {Array.from({ length: rows }).map((_, r) => (
        <div key={`row-${r}`} className="flex gap-4 py-2 border-b border-border/40 last:border-0">
          {Array.from({ length: cols }).map((_, c) => (
            <Skeleton key={`cell-${r}-${c}`} className="h-4 flex-1 bg-muted/40" />
          ))}
        </div>
      ))}
    </div>
  )
}

export function CardSkeleton({ count = 3 }: { count?: number }) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
      {Array.from({ length: count }).map((_, i) => (
        <div key={`card-${i}`} className="border border-border rounded-lg p-4 bg-card space-y-3">
          <Skeleton className="h-5 w-1/2 bg-muted/60" />
          <Skeleton className="h-28 w-full bg-muted/40 rounded" />
          <div className="space-y-1.5 pt-2">
            <Skeleton className="h-3 w-3/4 bg-muted/40" />
            <Skeleton className="h-3 w-1/2 bg-muted/40" />
          </div>
        </div>
      ))}
    </div>
  )
}

export function PipelineSkeleton() {
  return (
    <div className="flex items-center gap-4 p-4 border border-border rounded-lg bg-card/60">
      <Skeleton className="h-28 w-28 rounded bg-muted/50" />
      <Skeleton className="h-2 w-8 bg-muted/40" />
      <Skeleton className="h-28 w-28 rounded bg-muted/50" />
      <Skeleton className="h-2 w-8 bg-muted/40" />
      <Skeleton className="h-28 w-28 rounded bg-muted/50" />
    </div>
  )
}

