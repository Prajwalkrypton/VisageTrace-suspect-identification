import { useState } from "react";
import { useDemoSamples } from "@/api/hooks";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";

interface DemoPickerProps {
  onSketchFile: (f: File | null) => void;
  onCctvFile: (f: File | null) => void;
  disabled?: boolean;
}

/** Converts a fetched Blob to a PNG File so the dropzone accepts it as an upload-ready image. */
async function blobToFile(blob: Blob, filename: string): Promise<File> {
  // MSW serves SVG placeholders. We draw them onto a canvas and re-export as PNG
  // so the backend receives a real raster (not an SVG that might confuse the model).
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth || 256;
      canvas.height = img.naturalHeight || 256;
      const ctx = canvas.getContext("2d");
      if (!ctx) { reject(new Error("canvas ctx")); return; }
      ctx.drawImage(img, 0, 0);
      canvas.toBlob((pngBlob) => {
        URL.revokeObjectURL(url);
        if (!pngBlob) { reject(new Error("toBlob")); return; }
        resolve(new File([pngBlob], filename, { type: "image/png" }));
      }, "image/png");
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("img load")); };
    img.src = url;
  });
}

export function DemoPicker({ onSketchFile, onCctvFile, disabled }: DemoPickerProps) {
  const { data: samples, isLoading } = useDemoSamples();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selected = samples?.find((s) => s.id === selectedId) ?? null;

  async function handleSelect(id: string) {
    const sample = samples?.find((s) => s.id === id);
    if (!sample) return;
    setSelectedId(id);
    setError(null);
    setLoading(true);
    try {
      const fetches: Promise<void>[] = [];
      if (sample.sketch_url) {
        fetches.push(
          fetch(sample.sketch_url)
            .then((r) => r.blob())
            .then((b) => blobToFile(b, `demo_sketch_${id}.png`))
            .then(onSketchFile)
        );
      } else {
        onSketchFile(null);
      }
      if (sample.cctv_url) {
        fetches.push(
          fetch(sample.cctv_url)
            .then((r) => r.blob())
            .then((b) => blobToFile(b, `demo_cctv_${id}.png`))
            .then(onCctvFile)
        );
      } else {
        onCctvFile(null);
      }
      await Promise.all(fetches);
    } catch {
      setError("Failed to load demo images.");
    } finally {
      setLoading(false);
    }
  }

  if (isLoading) {
    return <Skeleton className="h-9 w-full" />;
  }

  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
        Demo case
      </span>

      <Select
        value={selectedId ?? ""}
        onValueChange={handleSelect}
        disabled={disabled || loading}
      >
        <SelectTrigger className="h-9 text-xs">
          <SelectValue placeholder={loading ? "Loading…" : "Select a demo case…"} />
        </SelectTrigger>
        <SelectContent>
          {samples?.map((s) => (
            <SelectItem key={s.id} value={s.id} className="text-xs">
              {s.title}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      {/* Condition badge + expected subject code shown for presenter context */}
      {selected && (
        <div className="flex items-center gap-2 flex-wrap">
          {selected.condition && (
            <Badge variant="secondary" className="text-[10px]">
              {selected.condition}
            </Badge>
          )}
          {selected.expected_subject_code && (
            <span className="font-mono text-[10px] text-muted-foreground">
              {selected.expected_subject_code}
            </span>
          )}
        </div>
      )}

      {error && (
        <p className="text-xs text-destructive" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

