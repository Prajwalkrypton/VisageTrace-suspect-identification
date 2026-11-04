import { useCallback } from "react";
import { motion, type Variants } from "motion/react";
import { FileUp, GitMerge, ListOrdered } from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { useInvestigateForm } from "./useInvestigateForm";
import { useIdentify } from "@/api/hooks";
import { EvidencePanel } from "./EvidencePanel";
import { PipelineCanvas } from "./PipelineCanvas";
import { ResultsPanel } from "./ResultsPanel";
import type { ApiError } from "@/api/client";

// Column enter animation per spec: opacity 0→1, y 6→0, 180ms, stagger 40ms
const COL_VARIANTS: Variants = {
  hidden: { opacity: 0, y: 6 },
  visible: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: {
      duration: 0.18,
      delay: i * 0.04,
      ease: [0.2, 0.8, 0.2, 1] as [number, number, number, number],
    },
  }),
};

function ColHeader({ icon: Icon, label }: { icon: React.ElementType; label: string }) {
  return (
    <div className="flex items-center gap-2 pb-3 border-b border-border text-xs font-semibold uppercase tracking-wider text-muted-foreground">
      <Icon className="h-4 w-4" />
      <span>{label}</span>
    </div>
  );
}

export function InvestigatePage() {
  const form = useInvestigateForm();
  const identify = useIdentify();

  const handleRun = useCallback(() => {
    if (!form.canRun || identify.isPending) return;
    identify.mutate(form.buildFormData());
  }, [form, identify]);

  const error = identify.error as ApiError | null;
  const sketchPreviewUrl = form.sketchFile ? URL.createObjectURL(form.sketchFile) : null;
  const cctvPreviewUrl = form.cctvFile ? URL.createObjectURL(form.cctvFile) : null;

  return (
    <div className="flex flex-col flex-1 h-full min-h-0">
      <PageHeader
        title="Investigate"
        description="Dual-lane suspect identification from forensic sketch and CCTV feed"
      />

      {/*
        Layout:
        >= 1440px: 340px | flex | 380px  (3 columns)
        1024-1439px: 340px | flex on top; 380px below (lg grid, matches take full width)
        < 1024px: single column
      */}
      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] xl:grid-cols-[340px_1fr_380px] gap-4 flex-1 min-h-0 overflow-auto">
        {/* Column 0: Evidence panel (340px) */}
        <motion.section
          custom={0}
          initial="hidden"
          animate="visible"
          variants={COL_VARIANTS}
          className="flex flex-col border border-border rounded-lg bg-card p-4 overflow-y-auto"
        >
          <ColHeader icon={FileUp} label="Evidence" />
          <div className="flex flex-col flex-1 mt-4">
            <EvidencePanel
              form={form}
              isPending={identify.isPending}
              onRun={handleRun}
            />
          </div>
        </motion.section>

        {/* Column 1: Pipeline canvas (flex) */}
        <motion.section
          custom={1}
          initial="hidden"
          animate="visible"
          variants={COL_VARIANTS}
          className="flex flex-col border border-border rounded-lg bg-card p-4 min-w-0 overflow-y-auto"
        >
          <ColHeader icon={GitMerge} label="Pipeline" />
          <div className="flex flex-col flex-1 mt-4">
            <PipelineCanvas
              response={identify.data ?? null}
              isPending={identify.isPending}
              error={error}
              sketchPreviewUrl={sketchPreviewUrl}
              cctvPreviewUrl={cctvPreviewUrl}
              hasSketchInput={Boolean(form.sketchFile)}
              hasCctvInput={Boolean(form.cctvFile)}
            />
          </div>
        </motion.section>

        {/* Column 2: Results / Matches panel (380px) */}
        {/* At lg (1024-1439px): spans both columns below; at xl: 3rd column */}
        <motion.section
          custom={2}
          initial="hidden"
          animate="visible"
          variants={COL_VARIANTS}
          className="flex flex-col border border-border rounded-lg bg-card p-4 lg:col-span-2 xl:col-span-1 overflow-y-auto"
        >
          <ColHeader icon={ListOrdered} label="Matches" />
          <div className="flex flex-col flex-1 mt-4">
            <ResultsPanel
              response={identify.data ?? null}
              isPending={identify.isPending}
            />
          </div>
        </motion.section>
      </div>
    </div>
  );
}
