import { describe, it, expect } from "vitest"
import { applyEmaSmoothing } from "./smoothing"
import type { SeriesPoint } from "@/api/types"

describe("applyEmaSmoothing", () => {
  it("returns unchanged points when weight is 0 or negative", () => {
    const raw: SeriesPoint[] = [
      { x: 1, y: 10 },
      { x: 2, y: 20 },
      { x: 3, y: 30 },
    ]
    expect(applyEmaSmoothing(raw, 0)).toEqual(raw)
    expect(applyEmaSmoothing(raw, -0.5)).toEqual(raw)
  })

  it("handles empty array cleanly", () => {
    expect(applyEmaSmoothing([], 0.6)).toEqual([])
  })

  it("computes EMA correctly with 0.6 weight", () => {
    const raw: SeriesPoint[] = [
      { x: 1, y: 10 },
      { x: 2, y: 20 },
    ]
    // Point 1: 10
    // Point 2: 0.6 * 10 + 0.4 * 20 = 6 + 8 = 14
    const smoothed = applyEmaSmoothing(raw, 0.6)
    expect(smoothed[0].y).toBe(10)
    expect(smoothed[1].y).toBe(14)
  })

  it("preserves null/NaN values without crashing", () => {
    const raw: SeriesPoint[] = [
      { x: 1, y: 10 },
      { x: 2, y: null },
      { x: 3, y: 20 },
    ]
    const smoothed = applyEmaSmoothing(raw, 0.6)
    expect(smoothed[0].y).toBe(10)
    expect(smoothed[1].y).toBeNull()
    // Next valid point computes from lastSmoothed (10): 0.6 * 10 + 0.4 * 20 = 14
    expect(smoothed[2].y).toBe(14)
  })
})

