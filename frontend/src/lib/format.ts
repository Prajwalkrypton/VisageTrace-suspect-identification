/** Formats a date string into an exact IST representation. */
export function formatIST(dateString: string): string {
  try {
    const d = new Date(dateString);
    if (isNaN(d.getTime())) return "—";
    return (
      d.toLocaleString("en-IN", {
        timeZone: "Asia/Kolkata",
        day: "2-digit",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      }) + " IST"
    );
  } catch {
    return dateString;
  }
}

/** Formats a date string into a readable relative duration. */
export function formatRelativeTime(dateString: string): string {
  try {
    const d = new Date(dateString);
    if (isNaN(d.getTime())) return "—";
    const now = Date.now();
    const diffSec = Math.floor((now - d.getTime()) / 1000);

    if (diffSec < 60) return "just now";
    const diffMin = Math.floor(diffSec / 60);
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHours = Math.floor(diffMin / 60);
    if (diffHours < 24) return `${diffHours}h ago`;
    const diffDays = Math.floor(diffHours / 24);
    if (diffDays === 1) return "yesterday";
    if (diffDays < 30) return `${diffDays}d ago`;
    return formatIST(dateString).split(",")[0];
  } catch {
    return dateString;
  }
}

export function formatCosine(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  return val.toFixed(3);
}

export function formatPercent(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  return `${Math.round(val * 100)}%`;
}

