import { Badge } from "@/components/ui/badge"
import { useHealth } from "@/api/hooks"

export function StatusChips() {
  const { data: health, isLoading } = useHealth()

  const isMock =
    health?.model_mode === "mock" || import.meta.env.VITE_USE_MSW === "true"
  const modelVersion = health?.model_version ?? "mock-0.1"
  const isDbOk = health?.db === "ok"
  const gallerySize = health?.gallery_size ?? 188

  return (
    <div className="flex items-center gap-2">
      <Badge
        variant="outline"
        className={
          isMock
            ? "border-caution text-caution bg-caution/10"
            : "border-match text-match bg-match/10"
        }
      >
        <span className="font-mono text-xs">
          {isLoading ? "Loading..." : `Model ${modelVersion}`}
        </span>
      </Badge>

      <Badge
        variant="outline"
        className="border-border text-muted-foreground bg-muted/40 flex items-center gap-1.5"
      >
        <span
          className={`h-1.5 w-1.5 rounded-full ${isDbOk ? "bg-match" : "bg-danger"}`}
        />
        <span className="text-xs">DB</span>
      </Badge>

      <Badge
        variant="outline"
        className="border-border text-muted-foreground bg-muted/40"
      >
        <span className="text-xs">
          Gallery <span className="font-mono num">{gallerySize}</span>
        </span>
      </Badge>
    </div>
  )
}
