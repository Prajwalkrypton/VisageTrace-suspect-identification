import { useHealth } from "@/api/hooks";
import { Database, Search } from "lucide-react";

interface SearchNodeProps {
  searchMs?: number;
  revealed: boolean;
}

export function SearchNode({ searchMs, revealed }: SearchNodeProps) {
  const { data: health } = useHealth();
  const gallerySize = health?.gallery_size ?? 188;

  if (!revealed) {
    return (
      <div className="flex flex-col items-center justify-center rounded-lg border border-border/60 bg-muted/10 p-3 h-[130px] w-[130px] text-center">
        <Search className="h-4 w-4 text-muted-foreground/40 mb-1" />
        <span className="text-xs font-semibold text-muted-foreground">Search</span>
        <span className="font-mono text-[10px] text-muted-foreground/40 mt-1">···</span>
      </div>
    );
  }

  return (
    <div className="flex flex-col justify-between rounded-lg border border-border bg-card p-3 h-[130px] w-[130px]">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-foreground">pgvector</span>
        <Search className="h-3.5 w-3.5 text-primary" />
      </div>

      <div className="flex flex-col gap-1 my-auto">
        <div className="flex items-center gap-1.5 text-muted-foreground">
          <Database className="h-3 w-3 shrink-0" />
          <span className="font-mono text-xs tabular-nums text-foreground">
            {gallerySize}
          </span>
          <span className="text-[10px]">identities</span>
        </div>
        <span className="text-[10px] text-muted-foreground">Cosine Top-k</span>
      </div>

      <div className="flex items-center justify-between border-t border-border/40 pt-1.5 font-mono text-[10px] text-muted-foreground">
        <span>Latency</span>
        <span className="tabular-nums text-foreground font-semibold">
          {searchMs !== undefined ? `${searchMs.toFixed(1)} ms` : "—"}
        </span>
      </div>
    </div>
  );
}
