import { useState } from "react"
import type { RunDetail } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent } from "@/components/ui/card"
import { Copy, Check, Sliders, Info, Clock, HardDrive } from "lucide-react"
import { toast } from "sonner"

interface ConfigTabProps {
  run: RunDetail
}

function objectToYaml(obj: unknown, indent = 0): string {
  const pad = "  ".repeat(indent)
  if (obj === null || obj === undefined) return "null"
  if (typeof obj === "boolean" || typeof obj === "number") return String(obj)
  if (typeof obj === "string") return `"${obj.replace(/"/g, '\\"')}"`
  if (Array.isArray(obj)) {
    return obj
      .map((item) => `${pad}- ${objectToYaml(item, indent + 1).trim()}`)
      .join("\n")
  }
  return Object.entries(obj as Record<string, unknown>)
    .map(([key, val]) => {
      if (val !== null && typeof val === "object" && !Array.isArray(val)) {
        return `${pad}${key}:\n${objectToYaml(val, indent + 1)}`
      }
      if (Array.isArray(val)) {
        return `${pad}${key}:\n${objectToYaml(val, indent + 1)}`
      }
      return `${pad}${key}: ${objectToYaml(val, 0)}`
    })
    .join("\n")
}

export function ConfigTab({ run }: ConfigTabProps) {
  const [copied, setCopied] = useState(false)
  const config = (run.config ?? {}) as Record<string, unknown>
  const summary = (run.summary ?? {}) as Record<string, unknown>

  const handleCopyYaml = async () => {
    try {
      const yamlStr = objectToYaml(config)
      await navigator.clipboard.writeText(yamlStr)
      setCopied(true)
      toast.success("Configuration copied as YAML")
      setTimeout(() => setCopied(false), 2000)
    } catch {
      toast.error("Failed to copy configuration")
    }
  }

  // Pre-defined sections per spec
  const sections: { title: string; data: Record<string, unknown> }[] = [
    { title: "Data & Augmentation", data: (config.data as Record<string, unknown>) ?? {} },
    { title: "Model Architecture", data: (config.model as Record<string, unknown>) ?? {} },
    { title: "Loss Objectives", data: (config.loss as Record<string, unknown>) ?? {} },
    { title: "Differentiable Augmentation (DiffAug)", data: (config.diffaug as Record<string, unknown>) ?? {} },
    {
      title: "Training & Optimization",
      data: ((config.finetune ?? config.train ?? config.pretrain) as Record<string, unknown>) ?? {},
    },
    { title: "Evaluation & Validation", data: (config.eval as Record<string, unknown>) ?? {} },
  ]

  return (
    <div className="flex flex-col gap-6">
      {/* Run Summary Block */}
      <Card className="bg-card/70 border-border">
        <CardContent className="p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Info className="h-4 w-4 text-primary" />
              <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
                Run Summary & Execution Stats
              </span>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={handleCopyYaml}
              className="h-7 text-xs gap-1.5"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-500" />
                  <span>Copied YAML</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy as YAML</span>
                </>
              )}
            </Button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 pt-1">
            <div className="flex flex-col gap-1 border-r border-border/60 pr-2">
              <span className="text-[11px] text-muted-foreground uppercase">Best Epoch</span>
              <span className="text-sm font-mono font-bold text-foreground">
                {String(summary.best_epoch ?? run.best_epoch ?? "—")}
              </span>
            </div>

            <div className="flex flex-col gap-1 border-r border-border/60 pr-2">
              <span className="text-[11px] text-muted-foreground uppercase">Epochs Run</span>
              <span className="text-sm font-mono font-bold text-foreground">
                {String(summary.epochs_run ?? "—")}
              </span>
            </div>

            <div className="flex flex-col gap-1 border-r border-border/60 pr-2">
              <span className="text-[11px] text-muted-foreground uppercase">Early Stopped</span>
              <div>
                <Badge
                  variant={summary.stopped_early ? "secondary" : "outline"}
                  className="text-[10px] font-mono uppercase"
                >
                  {summary.stopped_early ? "Yes" : "No"}
                </Badge>
              </div>
            </div>

            <div className="flex flex-col gap-1 border-r border-border/60 pr-2">
              <span className="text-[11px] text-muted-foreground uppercase flex items-center gap-1">
                <Clock className="h-3 w-3" /> Wall Time
              </span>
              <span className="text-sm font-mono font-bold text-foreground">
                {summary.wall_minutes != null ? `${String(summary.wall_minutes)}m` : "—"}
              </span>
            </div>

            <div className="flex flex-col gap-1">
              <span className="text-[11px] text-muted-foreground uppercase flex items-center gap-1">
                <HardDrive className="h-3 w-3" /> Target GPU
              </span>
              <span className="text-sm font-mono font-bold text-foreground truncate">
                {String(summary.gpu ?? "—")}
              </span>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Grouped Key-Value Tables */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {sections.map((section) => {
          const keys = Object.keys(section.data)
          if (keys.length === 0) return null

          return (
            <div
              key={section.title}
              className="rounded-lg border border-border bg-card overflow-hidden shadow-xs"
            >
              <div className="flex items-center gap-2 border-b border-border bg-muted/30 px-3.5 py-2">
                <Sliders className="h-3.5 w-3.5 text-primary" />
                <span className="text-xs font-semibold text-foreground">
                  {section.title}
                </span>
              </div>
              <div className="divide-y divide-border/60">
                {keys.map((k) => {
                  const val = section.data[k]
                  let formatted = String(val)
                  if (typeof val === "object" && val !== null) {
                    formatted = JSON.stringify(val)
                  }
                  return (
                    <div
                      key={k}
                      className="flex items-center justify-between px-3.5 py-1.5 text-xs hover:bg-muted/10 font-mono"
                    >
                      <span className="text-muted-foreground">{k}</span>
                      <span className="text-foreground font-semibold max-w-[60%] truncate text-right">
                        {formatted}
                      </span>
                    </div>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
