# Polish checklist

## Visual review (at 1440x900 and 1920x1080, then 1024x768)

- Alignment on the 4 px grid; consistent card padding; no orphan scrollbars; long names truncate with a tooltip.
- Numbers right-aligned in tables, mono where they are codes or timings, units present (ms, %, dB).
- Every page has loading, empty and error states (force each with MSW overrides).
- Re-check the "Do not" list in the design system on every page.

## Accessibility

- Every interactive element reachable by Tab, visible focus ring (primary colour, 2 px).
- Images have alt text: stage label for pipeline tiles, "Photo of <display_name>" for matches.
- Colour is never the only signal: threshold badges have text, heatmap cells show values.
- Contrast AA for text (muted text on cards included). Check with the browser accessibility panel.
- Dialogs trap focus and close on Escape (shadcn does this; do not break it).

## Performance

- Route-level code splitting for Training and Evaluation (charts are heavy).
- Images: `loading="lazy"` in grids; fixed width/height to avoid layout shift.
- `npm run build` output size listed in the README.

## Tests

- vitest suite green; at least: client, hooks, revealSchedule, FormData builder, MatchCard, smoothing, HistoryTable
  pagination.
- Optional Playwright smoke (MSW mode): open Investigate, pick a demo case, run, expect 3 match cards within 6 s.

## README (frontend/README.md)

Run modes (MSW vs backend), env vars, scripts, page map with one screenshot per page (in `frontend/docs/screens/`),
folder structure, how to regenerate types when the contract changes (copy from docs, never edit locally).
