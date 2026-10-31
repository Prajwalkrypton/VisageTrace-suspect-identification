# Motion specification

Library: `motion` (`motion/react`). Timing logic: `material/revealSchedule.ts` (tested; copy it unchanged).

## Principles

- Motion explains causality: each stage appears after the one that produced it; lanes run in parallel; fusion waits
  for both; matches arrive last. Nothing moves for decoration.
- Easing `[0.2, 0.8, 0.2, 1]` (ease-out) for reveals, linear for the scan line and connector dashes. No springs with
  overshoot.
- The response arrives all at once; the reveal is a replay of real stage timings (`stage.ms`), scaled and clamped by
  the schedule, total at most 4 s.
- `useReducedMotion()` true: no scan line, no dash flow, no count-up, all reveals instant (schedule handles it).

## Values

| Element | Property | Duration | Notes |
|---|---|---|---|
| UI hover/focus | colour, border | 120 ms | |
| Panel enter (page load) | opacity 0 -> 1, y 6 -> 0 | 180 ms | stagger 40 ms between the three columns |
| Stage tile reveal | opacity, filter blur(6px) -> 0, scale 0.98 -> 1 | schedule (250-700 ms) | |
| ms badge | opacity | 150 ms | after its tile finishes |
| Connector | stroke-dashoffset flow while processing; solid once the next tile revealed | 1.2 s loop | |
| Scan line | translateY -100% -> 100% | 1.4 s loop | `.vt-scanline` in theme-tokens.css |
| Fusion node | opacity, gate bars grow from 0 height | 450 ms | bars stagger 20 ms |
| Match card | opacity, y 8 -> 0 | 320 ms | stagger 110 ms |
| Probability count-up | number 0 -> value | equal to card duration | `animate()` from motion on a motion value |
| Feedback re-rank | AnimatePresence + layout animation on the list | 250 ms | rejected card exits with opacity and x -12 |

## usePipelineAnimation(response, reduced)

Returns `{ revealed: Set<key>, phase: "idle"|"processing"|"revealing"|"done", replay() }`. Implementation: on a new
response compute `buildRevealSchedule`, set timers for each step's `startMs` (clear them on unmount or on a new
response), mark keys revealed, set `done` after `totalDuration`. Components read `revealed.has(key)` and the step's
`durationMs` for their transition.
