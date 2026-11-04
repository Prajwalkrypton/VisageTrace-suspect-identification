import { useState } from "react"
import type { Artifact } from "@/api/types"
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Button } from "@/components/ui/button"
import { Download, LineChart, ZoomIn } from "lucide-react"

interface PlotGalleryProps {
  artifacts: Artifact[]
}

export function PlotGallery({ artifacts }: PlotGalleryProps) {
  const plots = artifacts.filter((a) => a.kind === "plot")
  const [selectedPlot, setSelectedPlot] = useState<Artifact | null>(null)

  if (plots.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center p-12 text-center border border-dashed rounded-lg bg-card/40">
        <LineChart className="h-8 w-8 text-muted-foreground mb-2" />
        <div className="text-sm font-medium">No Training Plots Available</div>
        <div className="text-xs text-muted-foreground mt-1">
          Loss, metric, and distribution plots will be archived here upon evaluation.
        </div>
      </div>
    )
  }

  return (
    <>
      <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
        {plots.map((plot) => (
          <div
            key={plot.url}
            onClick={() => setSelectedPlot(plot)}
            className="group relative cursor-pointer overflow-hidden rounded-lg border border-border bg-card p-2 hover:border-primary/50 transition-all shadow-xs"
          >
            <div className="aspect-video w-full overflow-hidden rounded bg-muted/30 flex items-center justify-center relative">
              <img
                src={plot.url}
                alt={plot.name}
                className="h-full w-full object-contain transition-transform duration-200 group-hover:scale-105"
              />
              <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center text-white gap-1.5 text-xs font-medium">
                <ZoomIn className="h-4 w-4" />
                <span>Enlarge</span>
              </div>
            </div>
            <div className="mt-2 flex items-center justify-between text-xs px-1">
              <span className="font-mono truncate text-muted-foreground group-hover:text-foreground">
                {plot.name}
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Lightbox Dialog */}
      <Dialog
        open={Boolean(selectedPlot)}
        onOpenChange={(open) => {
          if (!open) setSelectedPlot(null)
        }}
      >
        <DialogContent className="max-w-4xl p-6">
          <DialogHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <DialogTitle className="text-sm font-mono">
              {selectedPlot?.name}
            </DialogTitle>
            {selectedPlot && (
              <Button
                variant="outline"
                size="sm"
                asChild
                className="h-8 gap-1.5 text-xs"
              >
                <a
                  href={selectedPlot.url}
                  download={selectedPlot.name}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download Plot</span>
                </a>
              </Button>
            )}
          </DialogHeader>

          {selectedPlot && (
            <div className="mt-2 flex flex-col items-center justify-center bg-muted/20 rounded-lg p-2 max-h-[75vh] overflow-hidden">
              <img
                src={selectedPlot.url}
                alt={selectedPlot.name}
                className="max-h-[70vh] w-auto object-contain rounded"
              />
            </div>
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}

