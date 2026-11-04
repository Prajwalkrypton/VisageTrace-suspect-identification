import { useState, useEffect, useMemo } from "react"
import type { Artifact } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Badge } from "@/components/ui/badge"
import { Play, Pause, RotateCcw, Image as ImageIcon, Film } from "lucide-react"

interface SampleScrubberProps {
  artifacts: Artifact[]
}

interface ParsedSample {
  artifact: Artifact
  epoch: number
}

export function SampleScrubber({ artifacts }: SampleScrubberProps) {
  const [currentIndex, setCurrentIndex] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [showGif, setShowGif] = useState(false)

  // Extract and sort sample artifacts
  const samples = useMemo<ParsedSample[]>(() => {
    return artifacts
      .filter((a) => a.kind === "sample")
      .map((a, idx) => {
        const match =
          a.name.match(/epoch\s*(\d+)/i) || a.url.match(/epoch_?(\d+)/i)
        const epoch = match ? parseInt(match[1], 10) : idx + 1
        return { artifact: a, epoch }
      })
      .sort((a, b) => a.epoch - b.epoch)
  }, [artifacts])

  const gifArtifact = useMemo(() => {
    return artifacts.find(
      (a) => a.kind === "gif" || a.name.toLowerCase().includes("progress.gif")
    )
  }, [artifacts])

  // 2 fps playback loop (500ms per frame)
  useEffect(() => {
    if (!isPlaying || samples.length <= 1) return

    const timer = setInterval(() => {
      setCurrentIndex((prev) => (prev + 1) % samples.length)
    }, 500)

    return () => clearInterval(timer)
  }, [isPlaying, samples.length])

  if (samples.length === 0 && !gifArtifact) {
    return (
      <div className="flex flex-col items-center justify-center p-12 text-center border border-dashed rounded-lg bg-card/40">
        <ImageIcon className="h-8 w-8 text-muted-foreground mb-2" />
        <div className="text-sm font-medium">No Training Samples Found</div>
        <div className="text-xs text-muted-foreground mt-1">
          Sample checkpoints will appear here during training evaluations.
        </div>
      </div>
    )
  }

  const currentSample = samples[currentIndex]

  return (
    <div className="flex flex-col gap-4 rounded-lg border border-border bg-card p-4">
      {/* Header controls */}
      <div className="flex items-center justify-between flex-wrap gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-foreground">
            Epoch Sample Scrubber
          </span>
          {currentSample && !showGif && (
            <Badge variant="outline" className="font-mono text-xs font-semibold px-2">
              Epoch {currentSample.epoch}
            </Badge>
          )}
        </div>

        <div className="flex items-center gap-2">
          {gifArtifact && (
            <Button
              variant={showGif ? "default" : "outline"}
              size="sm"
              onClick={() => {
                setShowGif(!showGif)
                setIsPlaying(false)
              }}
              className="h-7 text-xs gap-1.5"
            >
              <Film className="h-3.5 w-3.5" />
              <span>{showGif ? "Show Epoch Frames" : "View progress.gif"}</span>
            </Button>
          )}

          {!showGif && samples.length > 1 && (
            <div className="flex items-center gap-1.5">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setIsPlaying(!isPlaying)}
                className="h-7 text-xs gap-1.5"
              >
                {isPlaying ? (
                  <>
                    <Pause className="h-3.5 w-3.5" />
                    <span>Pause</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" />
                    <span>Play (2 fps)</span>
                  </>
                )}
              </Button>
              <Button
                variant="ghost"
                size="icon"
                onClick={() => {
                  setIsPlaying(false)
                  setCurrentIndex(0)
                }}
                title="Reset to first epoch"
                className="h-7 w-7"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </Button>
            </div>
          )}
        </div>
      </div>

      {/* Main Image Display */}
      <div className="flex flex-col items-center justify-center min-h-[360px] max-h-[480px] bg-muted/20 rounded-md border border-border/60 p-2 overflow-hidden">
        {showGif && gifArtifact ? (
          <div className="flex flex-col items-center">
            <img
              src={gifArtifact.url}
              alt="progress.gif"
              className="max-h-[440px] w-auto object-contain rounded"
            />
            <span className="text-xs font-mono text-muted-foreground mt-2">
              Full training timelapse (progress.gif)
            </span>
          </div>
        ) : currentSample ? (
          <div className="flex flex-col items-center">
            <img
              src={currentSample.artifact.url}
              alt={currentSample.artifact.name}
              className="max-h-[420px] w-auto object-contain rounded shadow-sm"
            />
            <span className="text-xs font-mono text-muted-foreground mt-2">
              {currentSample.artifact.name}
            </span>
          </div>
        ) : null}
      </div>

      {/* Slider Scrubber */}
      {!showGif && samples.length > 1 && (
        <div className="flex items-center gap-4 px-2 pt-1">
          <span className="text-xs font-mono text-muted-foreground shrink-0">
            Ep {samples[0].epoch}
          </span>
          <Slider
            value={[currentIndex]}
            min={0}
            max={samples.length - 1}
            step={1}
            onValueChange={(val) => {
              setIsPlaying(false)
              if (val.length > 0) setCurrentIndex(val[0])
            }}
            className="flex-1 cursor-pointer"
          />
          <span className="text-xs font-mono text-muted-foreground shrink-0">
            Ep {samples[samples.length - 1].epoch}
          </span>
        </div>
      )}
    </div>
  )
}

