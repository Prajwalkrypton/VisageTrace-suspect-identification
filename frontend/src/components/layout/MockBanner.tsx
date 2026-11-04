import { AlertTriangle } from "lucide-react"
import { useHealth } from "@/api/hooks"

export function MockBanner() {
  const { data: health } = useHealth()
  const isMock =
    health?.model_mode === "mock" || import.meta.env.VITE_USE_MSW === "true"

  if (!isMock) return null

  return (
    <div className="bg-caution/10 border-b border-caution/20 px-4 py-1.5 flex items-center justify-between text-xs text-caution">
      <div className="flex items-center gap-2">
        <AlertTriangle className="h-3.5 w-3.5" />
        <span>Mock mode active — using local fixtures and synthetic pipeline</span>
      </div>
      <span className="font-mono text-[11px] text-caution/80">MSW v2</span>
    </div>
  )
}
