import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { mediaUrl } from "@/api/client";
import type { Subject } from "@/api/types";

interface GalleryGridProps {
  subjects: Subject[];
  total: number;
  page: number;
  limit: number;
  onPageChange: (newPage: number) => void;
  onSelectSubject: (subject: Subject) => void;
}

export function GalleryGrid({
  subjects,
  total,
  page,
  limit,
  onPageChange,
  onSelectSubject,
}: GalleryGridProps) {
  const totalPages = Math.max(1, Math.ceil(total / limit));

  return (
    <div className="flex flex-col gap-6">
      {/* 6-8 per row at >=1440px (2 cols on mobile, 4 on md, 6 on xl, 8 on 2xl) */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 2xl:grid-cols-8 gap-3">
        {subjects.map((sub) => (
          <Card
            key={sub.id}
            onClick={() => onSelectSubject(sub)}
            className="group flex flex-col overflow-hidden border-border bg-card hover:border-primary/60 hover:shadow-md transition-all cursor-pointer p-2 gap-2"
          >
            {/* 1:1 Photo */}
            <div className="relative aspect-square w-full overflow-hidden rounded bg-muted">
              <img
                src={mediaUrl(sub.photo_url)}
                alt={`Photo of ${sub.display_name}`}
                className="h-full w-full object-cover group-hover:scale-105 transition-transform duration-300"
                loading="lazy"
              />
              <Badge
                variant="secondary"
                className="absolute right-1 top-1 text-[9px] px-1 py-0 uppercase bg-background/80 backdrop-blur-sm border border-border/40 font-mono"
              >
                {sub.split}
              </Badge>
            </div>

            {/* Info */}
            <div className="flex flex-col min-w-0">
              <span className="truncate text-xs font-semibold text-foreground group-hover:text-primary transition-colors">
                {sub.display_name}
              </span>
              <span className="font-mono text-[10px] text-muted-foreground truncate">
                {sub.subject_code}
              </span>
            </div>
          </Card>
        ))}
      </div>

      {/* Pagination Controls */}
      <div className="flex items-center justify-between text-xs text-muted-foreground pt-2 border-t border-border/40">
        <div>
          Showing{" "}
          <strong className="text-foreground font-mono">
            {total > 0 ? (page - 1) * limit + 1 : 0}
          </strong>{" "}
          to{" "}
          <strong className="text-foreground font-mono">
            {Math.min(page * limit, total)}
          </strong>{" "}
          of <strong className="text-foreground font-mono">{total}</strong> subjects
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

