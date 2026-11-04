import { useState, useEffect } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { ListOrdered } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { EmptyState } from "@/components/feedback/EmptyState";
import { MatchCard } from "./MatchCard";
import { CompareDialog } from "./CompareDialog";
import { useFeedback } from "@/api/hooks";
import type { IdentifyResponse, Match } from "@/api/types";

interface ResultsPanelProps {
  response: IdentifyResponse | null;
  isPending: boolean;
}

export function ResultsPanel({ response, isPending }: ResultsPanelProps) {
  const reducedMotion = Boolean(useReducedMotion());
  const [results, setResults] = useState<Match[]>([]);
  const [round, setRound] = useState<number>(0);
  const [compareMatch, setCompareMatch] = useState<Match | null>(null);

  // Sync with incoming response
  useEffect(() => {
    if (response) {
      setResults(response.results);
      setRound(response.round);
    } else {
      setResults([]);
      setRound(0);
    }
  }, [response]);

  const feedbackMutation = useFeedback(response?.query_id);

  const handleFeedback = (subjectId: number, label: -1 | 0 | 1) => {
    if (!response?.query_id) return;
    feedbackMutation.mutate(
      { subject_id: subjectId, label },
      {
        onSuccess: (data) => {
          setRound(data.round);
          setResults(data.results);
        },
      }
    );
  };

  if (isPending) {
    return (
      <div className="flex flex-col gap-3">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            Searching gallery…
          </span>
        </div>
        {[1, 2, 3].map((i) => (
          <div
            key={i}
            className="h-44 w-full animate-pulse rounded-md bg-muted/30 border border-border/40"
          />
        ))}
      </div>
    );
  }

  if (!response || results.length === 0) {
    return (
      <EmptyState
        icon={ListOrdered}
        title="No matches yet"
        description="Run an identification to see top suspect candidates from the gallery."
      />
    );
  }

  return (
    <div className="flex flex-col gap-3 min-w-0">
      {/* Panel header with candidate count and round badge */}
      <div className="flex items-center justify-between pb-1">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            Candidate matches
          </span>
          <span className="font-mono text-xs text-muted-foreground">
            ({results.length})
          </span>
        </div>

        {round > 0 && (
          <Badge
            variant="secondary"
            className="font-mono text-[10px] px-2 py-0.5 border border-primary/30 text-primary"
          >
            Round {round}
          </Badge>
        )}
      </div>

      {/* Animated list of match cards */}
      <div className="flex flex-col gap-3">
        <AnimatePresence mode="popLayout">
          {results.map((match, idx) => (
            <motion.div
              key={match.subject.id}
              layout
              initial={reducedMotion ? { opacity: 1 } : { opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={reducedMotion ? { opacity: 0 } : { opacity: 0, x: -12 }}
              transition={{
                duration: 0.32,
                delay: reducedMotion ? 0 : idx * 0.11,
                ease: [0.2, 0.8, 0.2, 1],
                layout: { duration: 0.25 },
              }}
            >
              <MatchCard
                match={match}
                threshold={response.threshold}
                onFeedback={handleFeedback}
                onCompare={setCompareMatch}
                isPendingFeedback={feedbackMutation.isPending}
                reducedMotion={reducedMotion}
                durationMs={320}
              />
            </motion.div>
          ))}
        </AnimatePresence>
      </div>

      {/* Compare dialog */}
      <CompareDialog
        open={Boolean(compareMatch)}
        onOpenChange={(open) => !open && setCompareMatch(null)}
        match={compareMatch}
        response={response}
      />
    </div>
  );
}
