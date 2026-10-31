# Frontend Phase 1: investigate flow (Prajwal, Day 1 evening - Day 2)

---

## F1.1 Evidence panel

Model: Sonnet. Expected: 40 min.

~~~
Follow CLAUDE.md. Read docs/frontend/phase_1_investigate_flow/context/01_investigate_spec.md (Evidence panel) and
docs/frontend/phase_0_scaffold_design/context/02_design_system.md.
Build features/investigate/{EvidencePanel, Dropzone, DemoPicker, FusionControls} and the three-column Investigate page
layout with responsive behaviour. Form state in one hook (useInvestigateForm) that builds the multipart FormData for
useIdentify (fusion, alpha, top_k). Vitest for the FormData builder (Auto, Manual alpha 0.7, Advanced score, sketch only).
Gate: F1.1 rows.
~~~

---

## F1.2 Pipeline canvas and animation

Model: Opus. Expected: 60 min.

~~~
Follow CLAUDE.md. Read docs/frontend/phase_1_investigate_flow/context/01_investigate_spec.md (Pipeline canvas, States),
docs/frontend/phase_1_investigate_flow/context/02_motion_spec.md, and
docs/frontend/phase_1_investigate_flow/material/revealSchedule.ts.
1. Copy revealSchedule.ts unchanged to src/features/investigate/ and copy
   docs/frontend/phase_1_investigate_flow/tests/revealSchedule.check.ts next to it; run it with npx tsx; port the
   assertions to revealSchedule.test.ts (vitest).
2. Build usePipelineAnimation, PipelineCanvas, Lane, StageTile, Connector (SVG), FusionNode (gate histogram),
   SearchNode, QualityStrip and the timings footer, following the motion values table exactly. Merge
   docs/frontend/phase_0_scaffold_design/material/theme-tokens.css (scan line) if not done in F0.2.
3. Record a short screen capture of one run with MSW (Playwright video or browser recording) and check the order and
   total time. Then emulate reduced motion and check instant reveal.
Gate: F1.2 rows, capture path.
~~~

---

## F1.3 Matches, feedback, compare, errors, detail page

Model: Opus. Expected: 60 min.

~~~
Follow CLAUDE.md. Read docs/frontend/phase_1_investigate_flow/context/01_investigate_spec.md (Matches panel,
CompareDialog, Query detail page) and the motion table in context/02_motion_spec.md.
Build ResultsPanel, MatchCard (count-up, cosine bar with threshold tick, region bars, badges, feedback actions),
CompareDialog + BeforeAfter (pointer and keyboard), error handling (422 highlights the offending tile), and the
/queries/:id detail page with replay. Vitest: MatchCard renders threshold states; feedback removes a rejected card
(MSW). Finally run the whole flow against the real backend (VITE_USE_MSW=false, Monisha's API in mock mode) if it is
running; otherwise mark that check "pending backend" and tell me.
Gate: F1.3 rows.
~~~
