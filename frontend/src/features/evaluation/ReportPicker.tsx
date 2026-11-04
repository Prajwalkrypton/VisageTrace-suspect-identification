import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Badge } from "@/components/ui/badge"
import { FileText } from "lucide-react"

interface ReportPickerProps {
  currentReport: string
  onSelectReport: (reportName: string) => void
  split?: string
  modelVersion?: string
}

export function ReportPicker({
  currentReport,
  onSelectReport,
  split,
  modelVersion,
}: ReportPickerProps) {
  const reports = [
    { id: "val_final", label: "val_final (Validation Split Benchmark)", split: "val" },
    { id: "test_final", label: "test_final (Frozen Test Split Benchmark)", split: "test" },
    { id: "baselines", label: "baselines (Pre-fusion Architecture Baselines)", split: "val" },
    { id: "ablations", label: "ablations (Loss & Fusion Ablation Suite)", split: "val" },
  ]

  return (
    <div className="flex items-center gap-3 flex-wrap">
      <div className="flex items-center gap-1.5 text-xs text-muted-foreground font-medium">
        <FileText className="h-4 w-4 text-primary" />
        <span>Benchmark Report:</span>
      </div>

      <Select value={currentReport} onValueChange={onSelectReport}>
        <SelectTrigger className="w-[320px] h-8 text-xs font-mono bg-muted/30">
          <SelectValue placeholder="Select a report" />
        </SelectTrigger>
        <SelectContent>
          {reports.map((r) => (
            <SelectItem key={r.id} value={r.id} className="text-xs cursor-pointer">
              <span className="font-mono font-medium">{r.id}</span>
              <span className="text-[11px] text-muted-foreground ml-2">({r.split})</span>
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      {split && (
        <Badge variant="outline" className="text-[11px] uppercase font-mono px-2 h-6">
          Split: {split}
        </Badge>
      )}

      {modelVersion && (
        <Badge variant="secondary" className="text-[11px] font-mono px-2 h-6">
          Model: {modelVersion}
        </Badge>
      )}
    </div>
  )
}

