import { useState } from "react";
import { Link } from "react-router-dom";
import { History, Play } from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { HistoryTable } from "./HistoryTable";
import { useQueries } from "@/api/hooks";
import { TableSkeleton } from "@/components/feedback/LoadingSkeleton";
import { EmptyState } from "@/components/feedback/EmptyState";
import { ErrorAlert } from "@/components/feedback/ErrorAlert";
import { Button } from "@/components/ui/button";

const PAGE_SIZE = 20;

export function HistoryPage() {
  const [page, setPage] = useState(1);
  const offset = (page - 1) * PAGE_SIZE;

  const { data, isLoading, error } = useQueries({
    limit: PAGE_SIZE,
    offset,
  });

  return (
    <div className="flex flex-col flex-1 gap-4">
      <PageHeader
        title="Query History"
        description="Audit log of forensic identifications, fusion configurations, and investigator feedback"
        actions={
          <Button asChild size="sm" className="gap-1.5 text-xs">
            <Link to="/investigate">
              <Play className="h-3.5 w-3.5" />
              New Investigation
            </Link>
          </Button>
        }
      />

      {isLoading && <TableSkeleton rows={8} cols={7} />}

      {error && (
        <ErrorAlert
          error={{
            error: "Failed to load query history",
            detail: (error as Error).message,
          }}
        />
      )}

      {!isLoading && !error && data && data.items.length === 0 && (
        <EmptyState
          icon={History}
          title="No identifications yet"
          description="Submitted suspect queries and feedback re-ranks will be archived here."
          actionLabel="Start Investigation"
          onAction={() => {}}
        />
      )}

      {!isLoading && !error && data && data.items.length > 0 && (
        <HistoryTable
          items={data.items}
          total={data.total}
          page={page}
          limit={PAGE_SIZE}
          onPageChange={setPage}
        />
      )}
    </div>
  );
}
