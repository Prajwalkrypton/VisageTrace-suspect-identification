// Pure scheduling logic for the pipeline reveal animation. Tested with tests/revealSchedule.check.ts.
// Target: frontend/src/features/investigate/revealSchedule.ts (used by usePipelineAnimation.ts).
import type { IdentifyResponse, Stage, StageKey } from "../../api/types";

export type Lane = "sketch" | "cctv";
export const LANES: Record<Lane, StageKey[]> = {
  sketch: ["sketch_input", "sketch_aligned", "sketch_photo"],
  cctv: ["cctv_input", "cctv_enhanced", "cctv_occlusion_mask", "cctv_restored"],
};

export interface RevealStep {
  key: StageKey | "fusion" | "search" | `match_${number}`;
  lane: Lane | "merge" | "results";
  startMs: number;      // when the reveal begins, relative to the response arriving
  durationMs: number;   // crossfade length
}

export const MOTION = {
  stageMin: 250,        // clamp of the per-stage reveal duration
  stageMax: 700,
  stageScale: 0.6,      // reveal duration = clamp(stage.ms * scale)
  gap: 80,              // pause between stages in one lane
  mergeDuration: 450,   // fusion node
  searchDuration: 350,
  matchStagger: 110,    // between the 3 match cards
  matchDuration: 320,
  maxTotal: 4000,       // whole sequence is compressed to fit this
} as const;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Lanes play in parallel; fusion starts when the slower lane finishes; then search, then the match cards. */
export function buildRevealSchedule(res: Pick<IdentifyResponse, "stages" | "results">, reducedMotion = false): RevealStep[] {
  if (reducedMotion) {
    const all: RevealStep[] = res.stages.map((s) => ({ key: s.key, lane: laneOf(s.key), startMs: 0, durationMs: 0 }));
    all.push({ key: "fusion", lane: "merge", startMs: 0, durationMs: 0 }, { key: "search", lane: "merge", startMs: 0, durationMs: 0 });
    res.results.forEach((r) => all.push({ key: `match_${r.rank}`, lane: "results", startMs: 0, durationMs: 0 }));
    return all;
  }
  const byKey = new Map<StageKey, Stage>(res.stages.map((s) => [s.key, s]));
  const steps: RevealStep[] = [];
  let laneEnd = 0;
  (Object.keys(LANES) as Lane[]).forEach((lane) => {
    let t = 0;
    let prevMs = 0;
    for (const key of LANES[lane]) {
      const st = byKey.get(key);
      if (!st) continue;
      const own = Math.max(0, st.ms - prevMs);          // stage ms values are cumulative within a branch
      prevMs = Math.max(prevMs, st.ms);
      const d = clamp(own * MOTION.stageScale, MOTION.stageMin, MOTION.stageMax);
      steps.push({ key, lane, startMs: t, durationMs: d });
      t += d + MOTION.gap;
    }
    laneEnd = Math.max(laneEnd, t);
  });
  steps.push({ key: "fusion", lane: "merge", startMs: laneEnd, durationMs: MOTION.mergeDuration });
  const searchStart = laneEnd + MOTION.mergeDuration + MOTION.gap;
  steps.push({ key: "search", lane: "merge", startMs: searchStart, durationMs: MOTION.searchDuration });
  const matchStart = searchStart + MOTION.searchDuration + MOTION.gap;
  res.results.forEach((r, i) =>
    steps.push({ key: `match_${r.rank}`, lane: "results", startMs: matchStart + i * MOTION.matchStagger, durationMs: MOTION.matchDuration }));

  const total = Math.max(...steps.map((s) => s.startMs + s.durationMs));
  if (total > MOTION.maxTotal) {
    const f = MOTION.maxTotal / total;
    return steps.map((s) => ({ ...s, startMs: Math.round(s.startMs * f), durationMs: Math.round(s.durationMs * f) }));
  }
  return steps;
}

export function laneOf(key: StageKey): Lane {
  return key.startsWith("sketch") ? "sketch" : "cctv";
}

export function totalDuration(steps: RevealStep[]): number {
  return steps.length ? Math.max(...steps.map((s) => s.startMs + s.durationMs)) : 0;
}

