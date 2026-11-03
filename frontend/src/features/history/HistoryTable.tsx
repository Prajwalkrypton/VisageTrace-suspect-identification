import { useNavigate } from "react-router-dom";
import { Pencil, Video, MessageSquare } from "lucide-react";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { Button } from "@/components/ui/button";
import { mediaUrl } from "@/api/client";
import { formatIST, formatRelativeTime, formatCosine, formatPercent } from "@/lib/format";
import type { QueryHistoryItem } from "@/api/types";
import { cn } from "@/lib/utils";

interface HistoryTableProps {
  items: QueryHistoryItem[];
  total: number;
  page: number;
  limit: number;
  onPageChange: (newPage: number) => void;
}

export function HistoryTable({
  items,
  total,
  page,
  limit,
  onPageChange,
}: HistoryTableProps) {
  const navigate = useNavigate();
  const totalPages = Math.max(1, Math.ceil(total / limit));

  return (
    <div className="flex flex-col gap-4">
      <div className="rounded-lg border border-border bg-card overflow-hidden">
        <TooltipProvider>
          <Table>
            <TableHeader className="bg-muted/40">
              <TableRow>
                <TableHead className="w-12 px-3">Preview</TableHead>
                <TableHead className="w-36">Time (IST)</TableHead>
                <TableHead className="w-24">Inputs</TableHead>
                <TableHead className="w-28">Fusion</TableHead>
                <TableHead>Top-1 Candidate</TableHead>
                <TableHead className="w-20 text-right">Cosine</TableHead>
                <TableHead className="w-20 text-right">Confidence</TableHead>
                <TableHead className="w-20 text-center">Status</TableHead>
                <TableHead className="w-20 text-right pr-4">Feedback</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {items.map((q) => {
                const top1 = q.top1;
                return (
                  <TableRow
                    key={q.query_id}
                    onClick={() => navigate(`/queries/${q.query_id}`)}
                    className="cursor-pointer hover:bg-muted/50 transition-colors"
                  >
                    {/* 40px Thumbnail */}
                    <TableCell className="px-3 py-2">
                      <div className="h-10 w-10 shrink-0 overflow-hidden rounded border border-border bg-muted">
                        {q.thumbnail_url ? (
                          <img
                            src={mediaUrl(q.thumbnail_url)}
                            alt="Query thumbnail"
                            className="h-full w-full object-cover"
                            loading="lazy"
                          />
                        ) : (
                          <div className="flex h-full w-full items-center justify-center text-[10px] text-muted-foreground/40 font-mono">
                            ···
                          </div>
                        )}
                      </div>
                    </TableCell>

                    {/* Relative Time with exact IST Tooltip */}
                    <TableCell className="text-xs">
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="font-mono text-muted-foreground underline decoration-dotted underline-offset-2">
                            {formatRelativeTime(q.created_at)}
                          </span>
                        </TooltipTrigger>
                        <TooltipContent className="font-mono text-xs">
                          {formatIST(q.created_at)}
                        </TooltipContent>
                      </Tooltip>
                    </TableCell>

                    {/* Input Icons */}
                    <TableCell>
                      <div className="flex items-center gap-1.5 text-muted-foreground">
                        {q.has_sketch && (
                          <span title="Sketch input provided">
                            <Pencil className="h-3.5 w-3.5 text-primary" />
                          </span>
                        )}
                        {q.has_cctv && (
                          <span title="CCTV input provided">
                            <Video className="h-3.5 w-3.5 text-primary" />
                          </span>
                        )}
                        {!q.has_sketch && !q.has_cctv && (
                          <span className="text-[10px] text-muted-foreground/50">—</span>
                        )}
                      </div>
                    </TableCell>

                    {/* Fusion Method Badge */}
                    <TableCell>
                      <Badge variant="outline" className="text-[10px] capitalize font-mono">
                        {q.fusion_method}
                      </Badge>
                    </TableCell>

                    {/* Top-1 Candidate */}
                    <TableCell>
                      {top1 ? (
                        <div className="flex items-center gap-2.5">
                          <div className="h-8 w-8 shrink-0 overflow-hidden rounded border border-border bg-muted">
                            <img
                              src={mediaUrl(top1.subject.photo_url)}
                              alt={top1.subject.display_name}
                              className="h-full w-full object-cover"
                              loading="lazy"
                            />
                          </div>
                          <div className="flex flex-col min-w-0">
                            <span className="truncate text-xs font-medium text-foreground">
                              {top1.subject.display_name}
                            </span>
                            <span className="font-mono text-[10px] text-muted-foreground">
                              {top1.subject.subject_code}
                            </span>
                          </div>
                        </div>
                      ) : (
                        <span className="text-xs text-muted-foreground/60">No match</span>
                      )}
                    </TableCell>

                    {/* Cosine */}
                    <TableCell className="text-right font-mono text-xs tabular-nums text-foreground">
                      {top1 ? formatCosine(top1.cosine) : "—"}
                    </TableCell>

                    {/* Confidence Probability */}
                    <TableCell className="text-right font-mono text-xs font-semibold tabular-nums text-foreground">
                      {top1 ? formatPercent(top1.probability) : "—"}
                    </TableCell>

                    {/* Above/Below Threshold Dot */}
                    <TableCell className="text-center">
                      {top1 ? (
                        <span
                          className={cn(
                            "inline-block h-2 w-2 rounded-full",
                            top1.above_threshold
                              ? "bg-[hsl(var(--match))] shadow-[0_0_6px_rgba(16,185,129,0.5)]"
                              : "bg-[hsl(var(--caution))] shadow-[0_0_6px_rgba(245,158,11,0.5)]"
                          )}
                          title={top1.above_threshold ? "Above threshold" : "Below threshold"}
                        />
                      ) : (
                        <span className="text-muted-foreground/40">—</span>
                      )}
                    </TableCell>

                    {/* Feedback Count */}
                    <TableCell className="text-right pr-4 font-mono text-xs text-muted-foreground">
                      {q.feedback_count > 0 ? (
                        <span className="inline-flex items-center gap-1 text-primary">
                          <MessageSquare className="h-3 w-3" />
                          {q.feedback_count}
                        </span>
                      ) : (
                        <span className="text-muted-foreground/40">0</span>
                      )}
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </TooltipProvider>
      </div>

      {/* Pagination Controls */}
      <div className="flex items-center justify-between text-xs text-muted-foreground px-1">
        <div>
          Showing{" "}
          <strong className="text-foreground font-mono">
            {total > 0 ? (page - 1) * limit + 1 : 0}
          </strong>{" "}
          to{" "}
          <strong className="text-foreground font-mono">
            {Math.min(page * limit, total)}
          </strong>{" "}
          of <strong className="text-foreground font-mono">{total}</strong> queries
        </div>

        <div className="flex items-center gap-2">
          <Button
            size="sm"
            variant="outline"
            className="h-8 px-3 text-xs"
            disabled={page <= 1}
            onClick={() => onPageChange(page - 1)}
          >
            Previous
          </Button>
          <span className="font-mono text-xs">
            {page} / {totalPages}
          </span>
          <Button
            size="sm"
            variant="outline"
            className="h-8 px-3 text-xs"
            disabled={page >= totalPages}
            onClick={() => onPageChange(page + 1)}
          >
            Next
          </Button>
        </div>
      </div>
    </div>
  );
}

