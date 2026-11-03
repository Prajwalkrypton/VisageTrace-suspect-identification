import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Slider } from "@/components/ui/slider";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Label } from "@/components/ui/label";
import type { FusionMode, AdvancedMethod } from "./useInvestigateForm";

const ADVANCED_OPTIONS: { value: AdvancedMethod; label: string }[] = [
  { value: "quality", label: "Quality-weighted" },
  { value: "score", label: "Score-weighted" },
  { value: "sketch_only", label: "Sketch only" },
  { value: "cctv_only", label: "CCTV only" },
];

interface FusionControlsProps {
  fusionMode: FusionMode;
  alpha: number;
  advancedMethod: AdvancedMethod;
  topK: number;
  onFusionMode: (m: FusionMode) => void;
  onAlpha: (a: number) => void;
  onAdvancedMethod: (m: AdvancedMethod) => void;
  onTopK: (k: number) => void;
  disabled?: boolean;
}

export function FusionControls({
  fusionMode,
  alpha,
  advancedMethod,
  topK,
  onFusionMode,
  onAlpha,
  onAdvancedMethod,
  onTopK,
  disabled,
}: FusionControlsProps) {
  return (
    <div className="flex flex-col gap-3">
      {/* Fusion mode toggle */}
      <div className="flex flex-col gap-1.5">
        <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Fusion
        </span>
        <ToggleGroup
          type="single"
          value={fusionMode}
          onValueChange={(v) => v && onFusionMode(v as FusionMode)}
          disabled={disabled}
          className="justify-start"
        >
          <ToggleGroupItem value="auto" className="h-8 px-3 text-xs">
            Auto
          </ToggleGroupItem>
          <ToggleGroupItem value="manual" className="h-8 px-3 text-xs">
            Manual
          </ToggleGroupItem>
          <ToggleGroupItem value="advanced" className="h-8 px-3 text-xs">
            Advanced
          </ToggleGroupItem>
        </ToggleGroup>
      </div>

      {/* Manual: α slider */}
      {fusionMode === "manual" && (
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <Label className="text-xs text-muted-foreground">Sketch weight α</Label>
            <span className="font-mono text-xs tabular-nums text-foreground">
              {alpha.toFixed(2)}
            </span>
          </div>
          <Slider
            min={0}
            max={1}
            step={0.05}
            value={[alpha]}
            onValueChange={([v]) => onAlpha(v)}
            disabled={disabled}
            className="w-full"
          />
          <p className="text-[10px] text-muted-foreground/60">
            0 = CCTV only · 1 = Sketch only
          </p>
        </div>
      )}

      {/* Advanced: method select */}
      {fusionMode === "advanced" && (
        <div className="flex flex-col gap-1.5">
          <Label className="text-xs text-muted-foreground">Method</Label>
          <Select
            value={advancedMethod}
            onValueChange={(v) => onAdvancedMethod(v as AdvancedMethod)}
            disabled={disabled}
          >
            <SelectTrigger className="h-8 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {ADVANCED_OPTIONS.map((o) => (
                <SelectItem key={o.value} value={o.value} className="text-xs">
                  {o.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}

      {/* Top-k select */}
      <div className="flex flex-col gap-1.5">
        <Label className="text-xs text-muted-foreground">Top matches (k)</Label>
        <Select
          value={String(topK)}
          onValueChange={(v) => onTopK(Number(v))}
          disabled={disabled}
        >
          <SelectTrigger className="h-8 text-xs">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {[1, 2, 3, 4, 5].map((k) => (
              <SelectItem key={k} value={String(k)} className="text-xs">
                {k}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
    </div>
  );
}

