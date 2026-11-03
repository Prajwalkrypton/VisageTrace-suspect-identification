import { useState } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
import { Eye, EyeOff } from "lucide-react";
import { BeforeAfter } from "./BeforeAfter";
import { mediaUrl } from "@/api/client";
import type { IdentifyResponse, Match, StageKey } from "@/api/types";

interface CompareDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  match: Match | null;
  response: IdentifyResponse | null;
}

export function CompareDialog({
  open,
  onOpenChange,
  match,
  response,
}: CompareDialogProps) {
  const [showRegions, setShowRegions] = useState(false);

  if (!match || !response) return null;

  const stageMap = new Map<StageKey, string>(
    response.stages.map((s) => [s.key, s.image_url])
  );

  const sketchInputUrl = mediaUrl(stageMap.get("sketch_input"));
  const sketchPhotoUrl = mediaUrl(stageMap.get("sketch_photo"));
  const cctvInputUrl = mediaUrl(stageMap.get("cctv_input"));
  const cctvRestoredUrl = mediaUrl(stageMap.get("cctv_restored"));
  const matchPhotoUrl = mediaUrl(match.subject.photo_url);

  // For query vs match: prefer cctv_restored if available, else sketch_photo
  const queryFinalUrl = cctvRestoredUrl || sketchPhotoUrl;
  const queryFinalLabel = cctvRestoredUrl ? "Restored CCTV" : "Synthesized Photo";

  const hasSketchBranch = Boolean(stageMap.get("sketch_input") && stageMap.get("sketch_photo"));
  const hasCctvBranch = Boolean(stageMap.get("cctv_input") && stageMap.get("cctv_restored"));

  const defaultTab = hasSketchBranch ? "sketch" : hasCctvBranch ? "cctv" : "match";

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-2xl bg-card border-border text-foreground">
        <DialogHeader>
          <div className="flex items-center justify-between pr-6">
            <div>
              <DialogTitle className="text-base font-semibold">
                Compare Evidence & Matches
              </DialogTitle>
              <DialogDescription className="text-xs text-muted-foreground mt-0.5">
                Side-by-side inspection for {match.subject.display_name} ({match.subject.subject_code})
              </DialogDescription>
            </div>

            {/* Region outlines toggle */}
            <Button
              variant="outline"
              size="sm"
              className="h-8 gap-1.5 text-xs px-2.5"
              onClick={() => setShowRegions((v) => !v)}
            >
              {showRegions ? (
                <>
                  <EyeOff className="h-3.5 w-3.5" />
                  Hide regions
                </>
              ) : (
                <>
                  <Eye className="h-3.5 w-3.5" />
                  Show regions
                </>
              )}
            </Button>
          </div>
        </DialogHeader>

        <Tabs defaultValue={defaultTab} className="w-full mt-2">
          <TabsList className="grid w-full grid-cols-3 bg-muted/50 h-9">
            <TabsTrigger
              value="sketch"
              disabled={!hasSketchBranch}
              className="text-xs"
            >
              Sketch → Photo
            </TabsTrigger>
            <TabsTrigger
              value="cctv"
              disabled={!hasCctvBranch}
              className="text-xs"
            >
              CCTV → Restored
            </TabsTrigger>
            <TabsTrigger value="match" className="text-xs">
              Query vs Match
            </TabsTrigger>
          </TabsList>

          {/* Tab 1: Sketch -> Photo */}
          <TabsContent value="sketch" className="mt-4 flex flex-col items-center">
            {hasSketchBranch ? (
              <BeforeAfter
                beforeUrl={sketchInputUrl}
                afterUrl={sketchPhotoUrl}
                beforeLabel="Input Sketch"
                afterLabel="GAN 1.0 Photo"
                showRegions={showRegions}
              />
            ) : (
              <p className="text-xs text-muted-foreground py-8">
                Sketch branch was not provided in this query.
              </p>
            )}
          </TabsContent>

          {/* Tab 2: CCTV -> Restored */}
          <TabsContent value="cctv" className="mt-4 flex flex-col items-center">
            {hasCctvBranch ? (
              <BeforeAfter
                beforeUrl={cctvInputUrl}
                afterUrl={cctvRestoredUrl}
                beforeLabel="CCTV Input"
                afterLabel="GAN 2.0 Restored"
                showRegions={showRegions}
              />
            ) : (
              <p className="text-xs text-muted-foreground py-8">
                CCTV branch was not provided in this query.
              </p>
            )}
          </TabsContent>

          {/* Tab 3: Query vs Match */}
          <TabsContent value="match" className="mt-4 flex flex-col items-center">
            <BeforeAfter
              beforeUrl={queryFinalUrl}
              afterUrl={matchPhotoUrl}
              beforeLabel={queryFinalLabel}
              afterLabel={`Gallery (${match.subject.subject_code})`}
              showRegions={showRegions}
            />
          </TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}

