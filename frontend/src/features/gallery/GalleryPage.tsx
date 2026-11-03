import { useState } from "react";
import { UserPlus, Search, Users } from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { GalleryGrid } from "./GalleryGrid";
import { SubjectSheet } from "./SubjectSheet";
import { EnrolDialog } from "./EnrolDialog";
import { useSubjects } from "@/api/hooks";
import { useDebounce } from "@/hooks/useDebounce";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { CardSkeleton } from "@/components/feedback/LoadingSkeleton";
import { EmptyState } from "@/components/feedback/EmptyState";
import { ErrorAlert } from "@/components/feedback/ErrorAlert";
import type { Subject } from "@/api/types";

const PAGE_SIZE = 48;

const SPLIT_TABS = [
  { value: "all", label: "All" },
  { value: "train", label: "Train" },
  { value: "val", label: "Val" },
  { value: "test", label: "Test" },
  { value: "enrolled", label: "Enrolled" },
];

export function GalleryPage() {
  const [splitTab, setSplitTab] = useState("all");
  const [searchInput, setSearchInput] = useState("");
  const [page, setPage] = useState(1);
  const [selectedSubject, setSelectedSubject] = useState<Subject | null>(null);
  const [enrolOpen, setEnrolOpen] = useState(false);

  const debouncedSearch = useDebounce(searchInput.trim(), 250);
  const offset = (page - 1) * PAGE_SIZE;

  const effectiveSplit = splitTab === "all" ? undefined : splitTab;

  const { data, isLoading, error } = useSubjects({
    split: effectiveSplit,
    q: debouncedSearch || undefined,
    limit: PAGE_SIZE,
    offset,
  });

  const handleTabChange = (val: string) => {
    setSplitTab(val);
    setPage(1);
  };

  const handleSearchChange = (val: string) => {
    setSearchInput(val);
    setPage(1);
  };

  return (
    <div className="flex flex-col flex-1 gap-5">
      <PageHeader
        title="Suspect Gallery"
        description="Index of enrolled suspect identities and baseline benchmark identities"
        actions={
          <Button
            size="sm"
            onClick={() => setEnrolOpen(true)}
            className="gap-1.5 text-xs"
          >
            <UserPlus className="h-3.5 w-3.5" />
            <span>Enrol Subject</span>
          </Button>
        }
      />

      {/* Toolbar: Split tabs + Search input + Count */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-border/60 pb-3">
        {/* Split Tabs */}
        <Tabs value={splitTab} onValueChange={handleTabChange}>
          <TabsList className="bg-muted/40 h-8">
            {SPLIT_TABS.map((tab) => (
              <TabsTrigger key={tab.value} value={tab.value} className="text-xs px-3">
                {tab.label}
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>

        {/* Search input + Count */}
        <div className="flex items-center gap-3">
          <div className="relative w-full sm:w-64">
            <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-muted-foreground" />
            <Input
              placeholder="Search code or name…"
              value={searchInput}
              onChange={(e) => handleSearchChange(e.target.value)}
              className="h-8 pl-8 text-xs bg-muted/20"
            />
          </div>

          {data && (
            <span className="font-mono text-xs text-muted-foreground shrink-0 tabular-nums">
              {data.total} identities
            </span>
          )}
        </div>
      </div>

      {/* Main Grid Content */}
      {isLoading && <CardSkeleton count={12} />}

      {error && (
        <ErrorAlert
          error={{
            error: "Failed to load gallery identities",
            detail: (error as Error).message,
          }}
        />
      )}

      {!isLoading && !error && data && data.items.length === 0 && (
        <EmptyState
          icon={Users}
          title="No identities found"
          description={
            searchInput || splitTab !== "all"
              ? "No subjects matched the specified filter or query string."
              : "Gallery is empty. Enrol a new identity to populate the index."
          }
          actionLabel="Clear Filters"
          onAction={() => {
            setSearchInput("");
            setSplitTab("all");
          }}
        />
      )}

      {!isLoading && !error && data && data.items.length > 0 && (
        <GalleryGrid
          subjects={data.items}
          total={data.total}
          page={page}
          limit={PAGE_SIZE}
          onPageChange={setPage}
          onSelectSubject={setSelectedSubject}
        />
      )}

      {/* Read-only Subject Sheet */}
      <SubjectSheet
        subject={selectedSubject}
        open={Boolean(selectedSubject)}
        onOpenChange={(open) => !open && setSelectedSubject(null)}
      />

      {/* Enrol Dialog */}
      <EnrolDialog open={enrolOpen} onOpenChange={setEnrolOpen} />
    </div>
  );
}
