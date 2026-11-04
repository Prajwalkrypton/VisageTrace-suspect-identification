import type { SeriesPoint } from "@/api/types";

/**
 * Exponential Moving Average (EMA) smoothing for time series points.
 * @param points Array of { x, y } data points
 * @param weight Smoothing weight between 0 (no smoothing) and 0.99 (heavy smoothing)
 * @returns Array of new smoothed SeriesPoints
 */
export function applyEmaSmoothing(
  points: SeriesPoint[],
  weight: number = 0
): SeriesPoint[] {
  if (weight <= 0 || points.length === 0) {
    return points;
  }

  const clampedWeight = Math.min(0.99, Math.max(0, weight));
  let lastSmoothed: number | null = null;

  return points.map((p) => {
    if (p.y === null || p.y === undefined || isNaN(p.y)) {
      return { x: p.x, y: null };
    }

    if (lastSmoothed === null) {
      lastSmoothed = p.y;
    } else {
      lastSmoothed = clampedWeight * lastSmoothed + (1 - clampedWeight) * p.y;
    }

    return {
      x: p.x,
      y: Number(lastSmoothed.toFixed(4)),
    };
  });
}

