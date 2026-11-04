import { describe, it, expect } from "vitest";
import { buildRevealSchedule, MOTION, totalDuration } from "./revealSchedule";
import fixture from "../../mocks/fixtures/identify_response.json";
import type { IdentifyResponse } from "../../api/types";

const res = fixture as IdentifyResponse;

describe("revealSchedule", () => {
  it("builds correct steps for dual-lane response", () => {
    const s = buildRevealSchedule(res);
    const keys = s.map((x) => x.key);

    expect(keys.filter((k) => String(k).startsWith("sketch")).length).toBe(3);
    expect(keys.filter((k) => String(k).startsWith("cctv")).length).toBe(4);
    expect(keys.includes("fusion")).toBe(true);
    expect(keys.includes("search")).toBe(true);
    expect(keys.filter((k) => String(k).startsWith("match_")).length).toBe(3);

    const at = (k: string) => s.find((x) => x.key === k)!;

    // Lanes start together at t=0
    expect(at("sketch_input").startMs).toBe(0);
    expect(at("cctv_input").startMs).toBe(0);

    // Order within lane
    expect(at("sketch_photo").startMs).toBeGreaterThan(at("sketch_aligned").startMs);

    // Fusion waits for both lanes
    const laneEnd = Math.max(
      at("sketch_photo").startMs + at("sketch_photo").durationMs,
      at("cctv_restored").startMs + at("cctv_restored").durationMs
    );
    expect(at("fusion").startMs).toBeGreaterThanOrEqual(laneEnd);

    // Search follows fusion
    expect(at("search").startMs).toBeGreaterThan(at("fusion").startMs);

    // Match cards stagger
    expect(at("match_1").startMs).toBeLessThan(at("match_2").startMs);
    expect(at("match_2").startMs).toBeLessThan(at("match_3").startMs);

    // Fits budget
    expect(totalDuration(s)).toBeLessThanOrEqual(MOTION.maxTotal);

    // Per-stage duration clamp
    for (const x of s.filter((x) => x.lane === "sketch" || x.lane === "cctv")) {
      expect(x.durationMs).toBeGreaterThanOrEqual(MOTION.stageMin * 0.5);
      expect(x.durationMs).toBeLessThanOrEqual(MOTION.stageMax);
    }
  });

  it("handles missing/single lane cleanly", () => {
    const sketchOnly = buildRevealSchedule({
      ...res,
      stages: res.stages.filter((x) => x.key.startsWith("sketch")),
    });
    expect(sketchOnly.filter((x) => x.lane === "cctv").length).toBe(0);
  });

  it("compresses schedule when stages are slow to fit maxTotal", () => {
    const slow = buildRevealSchedule({
      ...res,
      stages: res.stages.map((x, i) => ({ ...x, ms: 5000 * (i + 1) })),
    });
    expect(totalDuration(slow)).toBeLessThanOrEqual(MOTION.maxTotal);
  });

  it("reduced motion makes all steps instant (startMs=0, durationMs=0)", () => {
    const reduced = buildRevealSchedule(res, true);
    expect(reduced.every((x) => x.startMs === 0 && x.durationMs === 0)).toBe(true);
  });
});
