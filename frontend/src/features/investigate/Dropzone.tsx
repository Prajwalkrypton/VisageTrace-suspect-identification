import { useCallback, useEffect, useRef, useState } from "react";
import { useDropzone } from "react-dropzone";
import { UploadCloud, X, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const ACCEPTED_TYPES = { "image/png": [], "image/jpeg": [], "image/webp": [] };
const MAX_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

interface DropzoneProps {
  label: string;
  file: File | null;
  onFile: (f: File | null) => void;
  disabled?: boolean;
}

interface FileInfo {
  name: string;
  width: number;
  height: number;
  previewUrl: string;
}

export function Dropzone({ label, file, onFile, disabled }: DropzoneProps) {
  const [fileInfo, setFileInfo] = useState<FileInfo | null>(null);
  const [rejectMsg, setRejectMsg] = useState<string | null>(null);
  const prevUrlRef = useRef<string | null>(null);

  const clearPreview = useCallback(() => {
    if (prevUrlRef.current) {
      URL.revokeObjectURL(prevUrlRef.current);
      prevUrlRef.current = null;
    }
    setFileInfo(null);
  }, []);

  const loadPreview = useCallback((f: File) => {
    clearPreview();
    const url = URL.createObjectURL ? URL.createObjectURL(f) : "";
    prevUrlRef.current = url;
    const img = new Image();
    let loaded = false;
    img.onload = () => {
      loaded = true;
      setFileInfo({ name: f.name, width: img.naturalWidth || 256, height: img.naturalHeight || 256, previewUrl: url });
    };
    img.src = url;
    // JSDOM fallback where Image.onload is not automatically dispatched
    if (typeof window !== "undefined") {
      setTimeout(() => {
        if (!loaded) {
          setFileInfo({ name: f.name, width: 256, height: 256, previewUrl: url });
        }
      }, 20);
    }
  }, [clearPreview]);

  // Sync external file prop (e.g. from DemoPicker or external reset)
  useEffect(() => {
    if (!file) {
      clearPreview();
    } else {
      loadPreview(file);
    }
  }, [file, clearPreview, loadPreview]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: ACCEPTED_TYPES,
    maxSize: MAX_SIZE_BYTES,
    maxFiles: 1,
    disabled,
    onDropAccepted: (files) => {
      setRejectMsg(null);
      const f = files[0];
      onFile(f);
      loadPreview(f);
    },
    onDropRejected: (rejected) => {
      const err = rejected[0]?.errors[0];
      if (err?.code === "file-too-large") {
        setRejectMsg("File exceeds 10 MB limit.");
      } else if (err?.code === "file-invalid-type") {
        setRejectMsg("Only PNG, JPEG, or WebP images are accepted.");
      } else {
        setRejectMsg(err?.message ?? "File rejected.");
      }
    },
  });

  const handleRemove = (e: React.MouseEvent) => {
    e.stopPropagation();
    onFile(null);
    clearPreview();
    setRejectMsg(null);
  };

  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
        {label}
      </span>

      {fileInfo ? (
        // Filled state: preview + metadata
        <div className="relative flex items-start gap-3 rounded-md border border-border bg-muted/30 p-2">
          <img
            src={fileInfo.previewUrl}
            alt={`${label} preview`}
            className="h-24 w-24 shrink-0 rounded object-cover"
          />
          <div className="flex min-w-0 flex-1 flex-col gap-1 pt-0.5">
            <p className="truncate text-xs font-medium text-foreground">{fileInfo.name}</p>
            <p className="font-mono text-xs text-muted-foreground tabular-nums">
              {fileInfo.width} × {fileInfo.height}
            </p>
            <div className="mt-auto flex gap-1.5">
              {/* Replace triggers the dropzone click */}
              <div {...getRootProps({ onClick: (e) => e.stopPropagation() })}>
                <input {...getInputProps()} />
                <Button
                  size="sm"
                  variant="outline"
                  className="h-7 gap-1 px-2 text-xs"
                  onClick={() => (document.querySelector(`[data-dz-input-${label}]`) as HTMLInputElement)?.click()}
                >
                  <RefreshCw className="h-3 w-3" />
                  Replace
                </Button>
              </div>
              <Button
                size="sm"
                variant="ghost"
                className="h-7 gap-1 px-2 text-xs text-destructive hover:text-destructive"
                onClick={handleRemove}
              >
                <X className="h-3 w-3" />
                Remove
              </Button>
            </div>
          </div>
        </div>
      ) : (
        // Empty / drag state
        <div
          {...getRootProps()}
          className={cn(
            "flex h-24 cursor-pointer flex-col items-center justify-center gap-1.5 rounded-md border-2 border-dashed border-border text-center transition-colors",
            isDragActive && "border-primary bg-primary/5",
            disabled && "cursor-not-allowed opacity-50",
            !disabled && !isDragActive && "hover:border-primary/60 hover:bg-muted/30"
          )}
        >
          <input {...getInputProps()} />
          <UploadCloud className="h-5 w-5 text-muted-foreground" />
          <p className="text-xs text-muted-foreground">
            {isDragActive ? "Drop here" : "Drop or click to upload"}
          </p>
          <p className="text-[10px] text-muted-foreground/60">PNG · JPEG · WebP · max 10 MB</p>
        </div>
      )}

      {/* Inline rejection message — NOT a toast */}
      {rejectMsg && (
        <p className="text-xs text-destructive" role="alert">
          {rejectMsg}
        </p>
      )}
    </div>
  );
}

