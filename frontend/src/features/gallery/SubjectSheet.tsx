import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Badge } from "@/components/ui/badge";
import { mediaUrl } from "@/api/client";
import type { Subject } from "@/api/types";

interface SubjectSheetProps {
  subject: Subject | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function SubjectSheet({ subject, open, onOpenChange }: SubjectSheetProps) {
  if (!subject) return null;

  const attributes = Object.entries(subject.attributes ?? {});

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="bg-card border-border text-foreground w-full sm:max-w-md overflow-y-auto">
        <SheetHeader>
          <div className="flex items-center gap-2">
            <SheetTitle className="text-base font-semibold">
              {subject.display_name}
            </SheetTitle>
            <Badge variant="outline" className="font-mono text-[10px] uppercase">
              {subject.split}
            </Badge>
          </div>
          <SheetDescription className="font-mono text-xs text-muted-foreground">
            Subject ID #{subject.id} · {subject.subject_code}
          </SheetDescription>
        </SheetHeader>

        {/* Large Subject Photo */}
        <div className="mt-4 flex flex-col items-center">
          <div className="relative aspect-square w-full max-w-[280px] overflow-hidden rounded-lg border border-border bg-muted shadow-sm">
            <img
              src={mediaUrl(subject.photo_url)}
              alt={subject.display_name}
              className="h-full w-full object-cover"
            />
          </div>
        </div>

        {/* Attributes Table */}
        <div className="mt-6 flex flex-col gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            Metadata & Attributes
          </span>

          <div className="rounded-md border border-border bg-muted/20 divide-y divide-border/60">
            <div className="flex items-center justify-between p-2.5 text-xs">
              <span className="text-muted-foreground">Code</span>
              <span className="font-mono text-foreground font-medium">
                {subject.subject_code}
              </span>
            </div>
            <div className="flex items-center justify-between p-2.5 text-xs">
              <span className="text-muted-foreground">Dataset Split</span>
              <Badge variant="secondary" className="font-mono text-[10px]">
                {subject.split}
              </Badge>
            </div>
            {attributes.length > 0 ? (
              attributes.map(([key, value]) => (
                <div
                  key={key}
                  className="flex items-center justify-between p-2.5 text-xs"
                >
                  <span className="capitalize text-muted-foreground">{key}</span>
                  <span className="font-mono text-foreground">{String(value)}</span>
                </div>
              ))
            ) : (
              <div className="p-2.5 text-xs text-muted-foreground/60 italic">
                No additional custom attributes
              </div>
            )}
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
}

