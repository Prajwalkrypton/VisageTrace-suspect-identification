# Frontend Phase 1: validation

| Prompt | Check | Pass condition |
|---|---|---|
| F1.1 | dropzones | accept png/jpeg/webp, reject others and > 10 MB inline; preview + dimensions shown |
| F1.1 | demo picker | picking a demo fills both dropzones (MSW placeholders are SVG; convert to PNG blob via canvas before upload) |
| F1.1 | fusion controls | Auto/Manual/Advanced send the right multipart fields (vitest on the form-data builder) |
| F1.2 | schedule | revealSchedule.check.ts passes; the same assertions pass in vitest |
| F1.2 | animation | with MSW: processing state visible for ~900 ms, then reveal in order, total <= 4 s (record a screen capture GIF or video) |
| F1.2 | reduced motion | emulate prefers-reduced-motion: instant reveal, no scan line |
| F1.2 | single input | sketch only: CCTV lane shows "Not provided"; fusion node shows single input |
| F1.3 | matches | 3 cards, count-up, threshold tick on cosine bar, region bars, badges |
| F1.3 | feedback | "Not him" on #1 removes it and shows "Round 2" (MSW) |
| F1.3 | compare | three tabs, slider works with mouse and arrow keys |
| F1.3 | errors | MSW override returning 422 no_face_detected highlights the CCTV tile and shows the detail |
| F1.3 | detail page | /queries/:id replays and supports feedback |
| all | real backend | with VITE_USE_MSW=false against Monisha's backend (mock model) the full flow works |
