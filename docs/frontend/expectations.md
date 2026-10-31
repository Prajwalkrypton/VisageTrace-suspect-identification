# Frontend: expectations (Prajwal)

## What you build

A dark, dense, professional forensic dashboard in `frontend/` (React + TypeScript + Vite + Tailwind + shadcn/ui +
Motion + Recharts + TanStack Query). An investigator uploads a sketch and/or a CCTV frame, watches every pipeline stage
reveal in sequence, and gets the top 3 matches with photos, confidence, threshold status and per-region scores.
Training and evaluation pages show every graph the model produces.

It must look like an internal tool built by a careful team (think Linear, Vercel dashboard, Grafana), not a template.
`docs/frontend/phase_0_scaffold_design/context/02_design_system.md` is binding.

## Placeholders you must keep working

| Placeholder | Behaviour |
|---|---|
| `VITE_USE_MSW=true` | MSW serves every endpoint from `src/mocks/fixtures/` and draws SVG placeholders for `/media/*`; no backend needed |
| `VITE_USE_MSW=false` | Vite dev proxy sends `/api` and `/media` to `http://localhost:8000` |
| "MOCK" banner | shown whenever `/api/health` says `model_mode: "mock"` or an eval payload note contains "MOCK" |

## Definition of done

- Pages: Investigate, Query detail (replay), History, Gallery (+ enrol), Training, Evaluation, System.
- Investigate animation follows the motion spec; reduced-motion users get instant reveals.
- Every API call typed with `src/api/types.ts`; no `any`; errors shown with the ErrorResponse detail.
- Works at 1280x800 and 1920x1080; usable down to 1024 px wide; keyboard reachable; WCAG AA contrast.
- `npm run build`, `npm run lint`, `npm run test` all pass. Works against MSW and against Monisha's backend.
- Handover by Tue 3 Nov 18:00 with `frontend/README.md` (run modes, env vars, page map, screenshots).

## Phases

| Phase | Folder | Prompts |
|---|---|---|
| 0 Scaffold, design system, shell, API client, MSW | `phase_0_scaffold_design` | F0.1 - F0.3 |
| 1 Investigate flow (upload, animation, results, feedback, compare) | `phase_1_investigate_flow` | F1.1 - F1.3 |
| 2 History, gallery, training dashboard, evaluation, system | `phase_2_dashboards` | F2.1 - F2.3 |
| 3 Polish, accessibility, tests, handover | `phase_3_polish` | F3.1 - F3.2 |

## Stretch

Light theme; export a query as a one-page PDF (browser print stylesheet); keyboard shortcut palette (cmdk).
