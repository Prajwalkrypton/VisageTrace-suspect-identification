import { useHealth } from "@/api/hooks"
import { PageHeader } from "@/components/layout/PageHeader"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Activity,
  Database,
  Cpu,
  Layers,
  Thermometer,
  ShieldCheck,
  Globe,
  FileCode2,
  ExternalLink,
  BookOpen,
} from "lucide-react"

export function SystemPage() {
  const { data: health, isLoading } = useHealth()

  const apiBase = import.meta.env.VITE_API_BASE || "Direct /api proxy"
  const isMswActive = typeof window !== "undefined" && "navigator" in window

  return (
    <div className="flex flex-col flex-1 h-full gap-6">
      <PageHeader
        title="System Status"
        description="Runtime health, database connections, model weights, and inference configuration"
      />

      {/* Main Health Card */}
      <Card className="bg-card border-border shadow-xs">
        <CardHeader className="pb-3 border-b border-border/60">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-primary" />
              <CardTitle className="text-sm font-semibold uppercase tracking-wider">
                Forensic Engine Health Diagnostics
              </CardTitle>
            </div>
            {health && (
              <Badge
                variant={health.status === "ok" ? "default" : "destructive"}
                className="font-mono text-xs uppercase px-2.5"
              >
                {health.status}
              </Badge>
            )}
          </div>
        </CardHeader>
        <CardContent className="p-4">
          {isLoading ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
              {Array.from({ length: 6 }).map((_, i) => (
                <Skeleton key={i} className="h-16 w-full" />
              ))}
            </div>
          ) : health ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-4 font-mono">
              <div className="flex flex-col gap-1 border-r border-border/50 pr-2">
                <span className="text-[11px] text-muted-foreground uppercase flex items-center gap-1 font-sans">
                  <Database className="h-3 w-3" /> Database
                </span>
                <div className="flex items-center gap-1.5 mt-0.5">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      health.db ? "bg-emerald-500" : "bg-destructive"
                    }`}
                  />
                  <span className="text-xs font-bold text-foreground">
                    {health.db ? "Connected (pgvector)" : "Offline"}
                  </span>
                </div>
              </div>

              <div className="flex flex-col gap-1 border-r border-border/50 pr-2">
                <span className="text-[11px] text-muted-foreground uppercase flex items-center gap-1 font-sans">
                  <Cpu className="h-3 w-3" /> Model Mode
                </span>
                <div className="mt-0.5">
                  <Badge variant="outline" className="text-[11px] font-mono uppercase">
                    {health.model_mode}
                  </Badge>
                </div>
              </div>

              <div className="flex flex-col gap-1 border-r border-border/50 pr-2">
                <span className="text-[11px] text-muted-foreground uppercase flex items-center gap-1 font-sans">
                  <Layers className="h-3 w-3" /> Version
                </span>
                <span className="text-xs font-bold text-foreground truncate mt-0.5">
                  {health.model_version}
                </span>
              </div>

              <div className="flex flex-col gap-1 border-r border-border/50 pr-2">
                <span className="text-[11px] text-muted-foreground uppercase font-sans">
                  Gallery Size
                </span>
                <span className="text-xs font-bold text-foreground mt-0.5">
                  {health.gallery_size} subjects
                </span>
              </div>

              <div className="flex flex-col gap-1 border-r border-border/50 pr-2">
                <span className="text-[11px] text-muted-foreground uppercase flex items-center gap-1 font-sans">
                  <ShieldCheck className="h-3 w-3" /> Threshold
                </span>
                <span className="text-xs font-bold text-primary mt-0.5">
                  {health.threshold.toFixed(2)} (FAR 1%)
                </span>
              </div>

              <div className="flex flex-col gap-1">
                <span className="text-[11px] text-muted-foreground uppercase flex items-center gap-1 font-sans">
                  <Thermometer className="h-3 w-3" /> Temperature
                </span>
                <span className="text-xs font-bold text-foreground mt-0.5">
                  {health.temperature.toFixed(2)}
                </span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-muted-foreground">
              Unable to connect to /api/health endpoint.
            </div>
          )}
        </CardContent>
      </Card>

      {/* Network & Infrastructure Card */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <Card className="bg-card border-border shadow-xs">
          <CardHeader className="pb-2 border-b border-border/60">
            <div className="flex items-center gap-2">
              <Globe className="h-4 w-4 text-primary" />
              <CardTitle className="text-sm font-semibold uppercase tracking-wider">
                API Base & Mock Interceptor
              </CardTitle>
            </div>
          </CardHeader>
          <CardContent className="p-4 flex flex-col gap-3 font-mono text-xs">
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">VITE_API_BASE:</span>
              <span className="font-semibold text-foreground bg-muted/40 px-2 py-0.5 rounded">
                {apiBase}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">MSW Status:</span>
              <Badge variant="outline" className="border-primary/40 text-primary">
                {isMswActive ? "Active (Service Worker v2)" : "Disabled"}
              </Badge>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Application Build:</span>
              <span className="text-foreground">v0.1.0 (Vite 6 + React 19)</span>
            </div>
          </CardContent>
        </Card>

        {/* Documentation Links Card */}
        <Card className="bg-card border-border shadow-xs">
          <CardHeader className="pb-2 border-b border-border/60">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-primary" />
              <CardTitle className="text-sm font-semibold uppercase tracking-wider">
                Documentation & Engineering Links
              </CardTitle>
            </div>
          </CardHeader>
          <CardContent className="p-4 flex flex-col gap-2">
            <div className="flex items-center justify-between text-xs py-1">
              <div className="flex items-center gap-2">
                <FileCode2 className="h-3.5 w-3.5 text-muted-foreground" />
                <span className="font-medium text-foreground">Project README</span>
              </div>
              <Button variant="ghost" size="sm" asChild className="h-7 text-xs gap-1 font-mono">
                <a
                  href="https://github.com/Prajwal-K-P/VisageTrace_Project/blob/main/README.md"
                  target="_blank"
                  rel="noreferrer"
                >
                  <span>README.md</span>
                  <ExternalLink className="h-3 w-3" />
                </a>
              </Button>
            </div>

            <div className="flex items-center justify-between text-xs py-1 border-t border-border/40">
              <div className="flex items-center gap-2">
                <FileCode2 className="h-3.5 w-3.5 text-muted-foreground" />
                <span className="font-medium text-foreground">Run & Installation Instructions</span>
              </div>
              <Button variant="ghost" size="sm" asChild className="h-7 text-xs gap-1 font-mono">
                <a
                  href="https://github.com/Prajwal-K-P/VisageTrace_Project/blob/main/INSTRUCTIONS.md"
                  target="_blank"
                  rel="noreferrer"
                >
                  <span>INSTRUCTIONS.md</span>
                  <ExternalLink className="h-3 w-3" />
                </a>
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
