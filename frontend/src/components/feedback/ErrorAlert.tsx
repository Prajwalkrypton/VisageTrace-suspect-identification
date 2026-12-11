import { AlertCircle } from "lucide-react"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import type { ErrorResponse } from "@/api/types"

interface ErrorAlertProps {
  error:
    | ErrorResponse
    | {
        error?: string
        detail?: string
        request_id?: string | null
        message?: string
      }
  onRetry?: () => void
}

export function ErrorAlert({ error, onRetry }: ErrorAlertProps) {
  const err: {
    error?: string
    detail?: string
    request_id?: string | null
    message?: string
  } = error ?? {}
  const errorTitle = err.error || "Operation failed"
  const detail =
    err.detail ||
    ("message" in err && err.message
      ? err.message
      : "An unexpected system error occurred.")
  const requestId = err.request_id

  return (
    <Alert
      variant="destructive"
      className="border-danger/40 bg-danger/10 text-foreground my-4"
    >
      <AlertCircle className="h-4 w-4 text-danger" />
      <div className="flex flex-col gap-1 w-full ml-2">
        <div className="flex items-center justify-between">
          <AlertTitle className="text-xs font-semibold text-danger">
            {errorTitle}
          </AlertTitle>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="text-xs underline text-danger hover:text-danger/80 transition-colors"
            >
              Retry
            </button>
          )}
        </div>
        <AlertDescription className="text-xs text-muted-foreground">
          {detail}
        </AlertDescription>
        {requestId && (
          <div className="mt-1 flex items-center gap-1.5 text-[11px] text-muted-foreground font-mono">
            <span>request_id:</span>
            <span className="text-foreground/80">{requestId}</span>
          </div>
        )}
      </div>
    </Alert>
  )
}

