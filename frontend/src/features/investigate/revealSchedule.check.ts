// Copy to frontend/src/features/investigate/revealSchedule.check.ts next to revealSchedule.ts, then from frontend/:
//   npx tsx src/features/investigate/revealSchedule.check.ts
// Port the same assertions to vitest in revealSchedule.test.ts (F1.2).
import assert from "node:assert/strict";
import { buildRevealSchedule, MOTION, totalDuration } from "./revealSchedule";
import fixture from "../../mocks/fixtures/identify_response.json";
import type { IdentifyResponse } from "../../api/types";

const res = fixture as IdentifyResponse;
const s = buildRevealSchedule(res);

const keys = s.map((x) => x.key);
assert.equal(keys.filter((k) => String(k).startsWith("sketch")).length, 3);
assert.equal(keys.filter((k) => String(k).startsWith("cctv")).length, 4);
assert.ok(keys.includes("fusion") && keys.includes("search"));
assert.equal(keys.filter((k) => String(k).startsWith("match_")).length, 3);

const at = (k: string) => s.find((x) => x.key === k)!;
assert.equal(at("sketch_input").startMs, 0, "lanes start together");
assert.equal(at("cctv_input").startMs, 0, "lanes start together");
assert.ok(at("sketch_photo").startMs > at("sketch_aligned").startMs, "order within lane");
const laneEnd = Math.max(at("sketch_photo").startMs + at("sketch_photo").durationMs,
                         at("cctv_restored").startMs + at("cctv_restored").durationMs);
assert.ok(at("fusion").startMs >= laneEnd, "fusion waits for both lanes");
assert.ok(at("match_1").startMs < at("match_2").startMs && at("match_2").startMs < at("match_3").startMs, "stagger");
assert.ok(totalDuration(s) <= MOTION.maxTotal, "fits the time budget");
for (const x of s.filter((x) => x.lane === "sketch" || x.lane === "cctv")) {
  assert.ok(x.durationMs >= MOTION.stageMin * 0.5 && x.durationMs <= MOTION.stageMax, `duration clamp ${x.key}`);
}

const sketchOnly = buildRevealSchedule({ ...res, stages: res.stages.filter((x) => x.key.startsWith("sketch")) });
assert.equal(sketchOnly.filter((x) => x.lane === "cctv").length, 0, "missing lane is skipped");

const slow = buildRevealSchedule({ ...res, stages: res.stages.map((x, i) => ({ ...x, ms: 5000 * (i + 1) })) });
assert.ok(totalDuration(slow) <= MOTION.maxTotal, "compressed when the backend is slow");

const reduced = buildRevealSchedule(res, true);
assert.ok(reduced.every((x) => x.startMs === 0 && x.durationMs === 0), "reduced motion is instant");

console.log(`revealSchedule OK: ${s.length} steps, total ${totalDuration(s)} ms`);

