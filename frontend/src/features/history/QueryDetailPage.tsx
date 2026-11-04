import { useParams, Link } from "react-router-dom";
import { ArrowLeft, FileSearch, Calendar, Cpu, Layers } from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { useQueryDetail } from "@/api/hooks";
import { PipelineCanvas } from "@/features/investigate/PipelineCanvas";
import { ResultsPanel } from "@/features/investigate/ResultsPanel";
import { ErrorAlert } from "@/components/feedback/ErrorAlert";
import { PipelineSkeleton } from "@/components/feedback/LoadingSkeleton";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { mediaUrl } from "@/api/client";

export function QueryDetailPage() {
  const { id } = useParams<{ id: string }>();
  const { data: response, isLoading, error } = useQueryDetail(id);

  if (isLoading) {
    return (
      <div className="flex flex-col flex-1 gap-6">
        <PageHeader
          title={`Query ${id ? id.slice(0, 8) : ""}`}
          description="Loading forensic identification audit record…"
        />
        <PipelineSkeleton />
      </div>
    );
  }

  if (error || !response) {
    return (
      <div className="flex flex-col flex-1 gap-6">
        <PageHeader
          title="Query Detail"
          description="Forensic identification audit record"
          actions={
            <Button asChild variant="outline" size="sm" className="gap-1.5 text-xs">
              <Link to="/history">
                <ArrowLeft className="h-3.5 w-3.5" />
                Back to History
              </Link>
            </Button>
          }
        />
        <ErrorAlert
          error={
            error
              ? { error: "Query not found", detail: (error as Error).message }
              : { error: "Not found", detail: `Query ${id} could not be retrieved.` }
          }
        />
      </div>
    );
  }

  const sketchInput = response.stages.find((s) => s.key === "sketch_input");
  const cctvInput = response.stages.find((s) => s.key === "cctv_input");

  return (
    <div className="flex flex-col flex-1 h-full min-h-0">
      <PageHeader
        title={`Query ${response.query_id.slice(0, 8)}`}
        description={`Audit record from ${new Date(response.created_at).toLocaleString("en-IN", { timeZone: "Asia/Kolkata" })} IST`}
        actions={
          <Button asChild variant="outline" size="sm" className="gap-1.5 text-xs">
            <Link to="/history">
              <ArrowLeft className="h-3.5 w-3.5" />
              History
            </Link>
          </Button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] xl:grid-cols-[340px_1fr_380px] gap-4 flex-1 min-h-0 overflow-auto">
        {/* Column 0: Read-only Evidence Summary (340px) */}
        <section className="flex flex-col gap-4 border border-border rounded-lg bg-card p-4 overflow-y-auto">
          <div className="flex items-center gap-2 pb-3 border-b border-border text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            <FileSearch className="h-4 w-4" />
            <span>Stored Evidence</span>
          </div>

          {/* Stored sketch */}
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Sketch Input
            </span>
            {sketchInput ? (
              <div className="relative h-32 w-32 overflow-hidden rounded-md border border-border bg-muted">
                <img
                  src={mediaUrl(sketchInput.image_url)}
                  alt="Stored sketch"
                  className="h-full w-full object-cover"
                />
              </div>
            ) : (
              <div className="flex h-24 items-center justify-center rounded-md border border-dashed border-border bg-muted/20 text-xs text-muted-foreground">
                Not provided
              </div>
            )}
          </div>

          {/* Stored CCTV */}
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              CCTV Input
            </span>
            {cctvInput ? (
              <div className="relative h-32 w-32 overflow-hidden rounded-md border border-border bg-muted">
                <img
                  src={mediaUrl(cctvInput.image_url)}
                  alt="Stored CCTV"
                  className="h-full w-full object-cover"
                />
              </div>
            ) : (
              <div className="flex h-24 items-center justify-center rounded-md border border-dashed border-border bg-muted/20 text-xs text-muted-foreground">
                Not provided
              </div>
            )}
          </div>

          {/* Stored query metadata */}
          <div className="mt-auto flex flex-col gap-2 rounded-md bg-muted/30 p-3 border border-border/50 text-xs">
            <div className="flex items-center justify-between text-muted-foreground">
              <span className="flex items-center gap-1.5">
                <Cpu className="h-3 w-3" /> Model
              </span>
              <span className="font-mono text-foreground">{response.model_version}</span>
            </div>
            <div className="flex items-center justify-between text-muted-foreground">
              <span className="flex items-center gap-1.5">
                <Layers className="h-3 w-3" /> Fusion
              </span>
              <Badge variant="outline" className="font-mono text-[10px] capitalize">
                {response.fusion.method}
                {response.fusion.alpha !== null && ` (α=${response.fusion.alpha})`}
              </Badge>
            </div>
            <div className="flex items-center justify-between text-muted-foreground">
              <span className="flex items-center gap-1.5">
                <Calendar className="h-3 w-3" /> Round
              </span>
              <span className="font-mono text-foreground">{response.round}</span>
            </div>
          </div>
        </section>

        {/* Column 1: Pipeline Canvas (flex) */}
        <section className="flex flex-col border border-border rounded-lg bg-card p-4 min-w-0 overflow-y-auto">
          <PipelineCanvas
            response={response}
            isPending={false}
            error={null}
            hasSketchInput={Boolean(sketchInput)}
            hasCctvInput={Boolean(cctvInput)}
          />
        </section>

        {/* Column 2: Matches Panel (380px) */}
        <section className="flex flex-col border border-border rounded-lg bg-card p-4 lg:col-span-2 xl:col-span-1 overflow-y-auto">
          <ResultsPanel response={response} isPending={false} />
        </section>
      </div>
    </div>
  );
}
