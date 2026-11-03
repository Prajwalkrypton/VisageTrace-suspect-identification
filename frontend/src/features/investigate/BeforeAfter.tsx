import { useState, useRef, useCallback } from "react";

interface RegionBox {
  name: string;
  top: string;
  left: string;
  width: string;
  height: string;
}

const CANONICAL_REGIONS: RegionBox[] = [
  { name: "Brows", top: "24%", left: "18%", width: "64%", height: "14%" },
  { name: "Eyes", top: "36%", left: "18%", width: "64%", height: "14%" },
  { name: "Nose", top: "48%", left: "32%", width: "36%", height: "18%" },
  { name: "Mouth", top: "66%", left: "26%", width: "48%", height: "15%" },
  { name: "Jaw", top: "78%", left: "20%", width: "60%", height: "18%" },
];

interface BeforeAfterProps {
  beforeUrl: string;
  afterUrl: string;
  beforeLabel?: string;
  afterLabel?: string;
  showRegions?: boolean;
}

export function BeforeAfter({
  beforeUrl,
  afterUrl,
  beforeLabel = "Before",
  afterLabel = "After",
  showRegions = false,
}: BeforeAfterProps) {
  const [sliderPos, setSliderPos] = useState(50); // percentage 0-100
  const [isDragging, setIsDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const updatePosition = useCallback((clientX: number) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = clientX - rect.left;
    const pct = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setSliderPos(pct);
  }, []);

  const handlePointerDown = (e: React.PointerEvent) => {
    setIsDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    updatePosition(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (isDragging) {
      updatePosition(e.clientX);
    }
  };

  const handlePointerUp = (e: React.PointerEvent) => {
    setIsDragging(false);
    e.currentTarget.releasePointerCapture(e.pointerId);
  };

  // Keyboard navigation for slider handle
  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSliderPos((p) => Math.max(0, p - (e.shiftKey ? 10 : 2)));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSliderPos((p) => Math.min(100, p + (e.shiftKey ? 10 : 2)));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSliderPos(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSliderPos(100);
    }
  };

  return (
    <div
      ref={containerRef}
      className="relative aspect-square w-full max-w-[420px] mx-auto select-none overflow-hidden rounded-lg border border-border bg-black/40 touch-none cursor-ew-resize"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      tabIndex={0}
      role="slider"
      aria-label="Image comparison slider"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(sliderPos)}
      onKeyDown={handleKeyDown}
    >
      {/* "After" Image (Underneath, full view) */}
      <img
        src={afterUrl}
        alt={afterLabel}
        className="absolute inset-0 h-full w-full object-cover"
        draggable={false}
      />

      {/* "Before" Image (Clipped by slider position) */}
      <div
        className="absolute inset-0 overflow-hidden"
        style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
      >
        <img
          src={beforeUrl}
          alt={beforeLabel}
          className="absolute inset-0 h-full w-full object-cover"
          draggable={false}
        />
      </div>

      {/* Region boxes overlay if enabled */}
      {showRegions && (
        <div className="pointer-events-none absolute inset-0 z-20">
          {CANONICAL_REGIONS.map((r) => (
            <div
              key={r.name}
              className="absolute border border-primary/70 bg-primary/10 transition-opacity"
              style={{
                top: r.top,
                left: r.left,
                width: r.width,
                height: r.height,
              }}
            >
              <span className="absolute -top-3.5 left-1 font-mono text-[9px] uppercase tracking-wider text-primary font-bold drop-shadow">
                {r.name}
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Corner Labels */}
      <span className="pointer-events-none absolute left-2.5 top-2.5 z-30 rounded bg-background/80 px-2 py-0.5 font-mono text-[10px] text-foreground backdrop-blur-sm border border-border/40">
        {beforeLabel}
      </span>
      <span className="pointer-events-none absolute right-2.5 top-2.5 z-30 rounded bg-background/80 px-2 py-0.5 font-mono text-[10px] text-foreground backdrop-blur-sm border border-border/40">
        {afterLabel}
      </span>

      {/* Vertical divider line and handle */}
      <div
        className="pointer-events-none absolute inset-y-0 z-30 w-0.5 bg-foreground/90 shadow-[0_0_8px_rgba(0,0,0,0.8)]"
        style={{ left: `${sliderPos}%` }}
      >
        <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 flex h-8 w-8 items-center justify-center rounded-full border border-border bg-background shadow-md">
          <div className="flex items-center gap-0.5 text-muted-foreground">
            <span className="text-[10px]">◀</span>
            <span className="text-[10px]">▶</span>
          </div>
        </div>
      </div>
    </div>
  );
}
