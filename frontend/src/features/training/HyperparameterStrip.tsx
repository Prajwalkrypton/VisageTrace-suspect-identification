import type { RunDetail } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Cpu } from "lucide-react"

interface HyperparameterStripProps {
  run: RunDetail
}

export function HyperparameterStrip({ run }: HyperparameterStripProps) {
  const cfg = (run.config ?? {}) as Record<string, unknown>
  const lossCfg = (cfg.loss as Record<string, unknown>) ?? {}
  const diffaugCfg = (cfg.diffaug as Record<string, unknown>) ?? {}
  const trainCfg =
    ((cfg.finetune ?? cfg.train ?? cfg.pretrain) as Record<string, unknown>) ?? {}

  const batch = trainCfg.batch_size ?? cfg.batch_size ?? "—"
  const lrG = trainCfg.lr_g ?? cfg.lr_g ?? "—"
  const epochs = trainCfg.epochs ?? cfg.epochs ?? "—"
  const wL1 = lossCfg.w_l1 ?? "—"
  const wVgg = lossCfg.w_vgg ?? "—"
  const wIdMax = lossCfg.w_id_max ?? "—"
  const diffaugP = diffaugCfg.p ?? "—"

  const items = [
    { label: "Batch", value: String(batch) },
    { label: "lr_g", value: String(lrG) },
    { label: "Epochs", value: String(epochs) },
    { label: "w_l1", value: String(wL1) },
    { label: "w_vgg", value: String(wVgg) },
    { label: "w_id_max", value: String(wIdMax) },
    { label: "diffaug p", value: String(diffaugP) },
  ]

  return (
    <div className="flex items-center gap-2 overflow-x-auto py-1 px-3 rounded-md bg-muted/40 border border-border/60 text-xs">
      <div className="flex items-center gap-1 text-muted-foreground shrink-0 font-medium mr-1">
        <Cpu className="h-3.5 w-3.5 text-primary" />
        <span className="text-[11px] uppercase tracking-wider">H-Params:</span>
      </div>
      <div className="flex items-center gap-3 shrink-0">
        {items.map((item) => (
          <div key={item.label} className="flex items-center gap-1 font-mono">
            <span className="text-muted-foreground text-[11px]">{item.label}=</span>
            <Badge
              variant="outline"
              className="px-1.5 py-0 h-5 text-[11px] font-mono bg-background/80 border-border"
            >
              {item.value}
            </Badge>
          </div>
        ))}
      </div>
    </div>
  )
}
