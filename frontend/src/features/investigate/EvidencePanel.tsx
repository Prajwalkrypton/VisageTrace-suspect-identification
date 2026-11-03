import { useEffect } from "react";
import { Loader2, Play } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { Dropzone } from "./Dropzone";
import { DemoPicker } from "./DemoPicker";
import { FusionControls } from "./FusionControls";
import type { InvestigateFormState, InvestigateFormActions } from "./useInvestigateForm";

interface EvidencePanelProps {
  form: InvestigateFormState & InvestigateFormActions;
  isPending: boolean;
  onRun: () => void;
}

export function EvidencePanel({ form, isPending, onRun }: EvidencePanelProps) {
  // Ctrl/Cmd+Enter keyboard shortcut
  useEffect(() => {
    function handleKey(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && form.canRun && !isPending) {
        e.preventDefault();
        onRun();
      }
    }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [form.canRun, isPending, onRun]);

  return (
    <div className="flex flex-col gap-4 h-full">
      {/* Sketch dropzone */}
      <Dropzone
        label="Sketch"
        file={form.sketchFile}
        onFile={form.setSketchFile}
        disabled={isPending}
      />

      {/* CCTV dropzone */}
      <Dropzone
        label="CCTV"
        file={form.cctvFile}
        onFile={form.setCctvFile}
        disabled={isPending}
      />

      <Separator />

      {/* Demo case picker */}
      <DemoPicker
        onSketchFile={form.setSketchFile}
        onCctvFile={form.setCctvFile}
        disabled={isPending}
      />

      <Separator />

      {/* Fusion controls */}
      <FusionControls
        fusionMode={form.fusionMode}
        alpha={form.alpha}
        advancedMethod={form.advancedMethod}
        topK={form.topK}
        onFusionMode={form.setFusionMode}
        onAlpha={form.setAlpha}
        onAdvancedMethod={form.setAdvancedMethod}
        onTopK={form.setTopK}
        disabled={isPending}
      />

      <div className="mt-auto">
        <Button
          className="w-full gap-2"
          disabled={!form.canRun || isPending}
          onClick={onRun}
          aria-label={isPending ? "Processing identification" : "Run identification (Ctrl+Enter)"}
        >
          {isPending ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Processing…
            </>
          ) : (
            <>
              <Play className="h-4 w-4" />
              Run identification
            </>
          )}
        </Button>
        {form.canRun && !isPending && (
          <p className="mt-1 text-center text-[10px] text-muted-foreground/60">
            Ctrl+Enter
          </p>
        )}
      </div>
    </div>
  );
}

