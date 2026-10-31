# Stack and structure

## Stack

| Concern | Choice |
|---|---|
| Build | Vite, React (version the Vite react-ts template installs), TypeScript strict |
| Styling | Tailwind CSS (version shadcn's current `init` sets up) + CSS variables |
| Components | shadcn/ui (copy-in components) + lucide-react icons |
| Motion | `motion` package (formerly framer-motion): `import { motion, AnimatePresence } from "motion/react"` |
| Charts | Recharts through the shadcn `chart` component |
| Data | @tanstack/react-query, a small typed fetch client |
| Tables | @tanstack/react-table with the shadcn table |
| Routing | react-router (data router) |
| Upload | react-dropzone |
| Toasts | sonner (shadcn) |
| Mocking | msw v2 (browser worker) |
| Tests | vitest + @testing-library/react + jsdom; Playwright smoke test optional |
| Fonts | Geist Sans and Geist Mono (`geist` package or @fontsource) |

Use whatever current versions these tools install. Do not pin old majors, do not hand-write components shadcn provides.

## Structure

```
frontend/
├── index.html
├── vite.config.ts            path alias @ -> src; dev proxy /api and /media -> http://localhost:8000
├── .env.example              VITE_API_BASE= (empty = same origin via proxy), VITE_USE_MSW=true
├── public/mockServiceWorker.js
└── src/
    ├── main.tsx              starts MSW when VITE_USE_MSW=true, then renders
    ├── App.tsx, routes.tsx
    ├── api/types.ts          CONTRACT COPY, never edit here
    ├── api/client.ts         fetch wrapper: base URL, JSON, multipart, ApiError(ErrorResponse), mediaUrl()
    ├── api/hooks.ts          useHealth, useIdentify, useQueries, useQuery, useFeedback, useSubjects, useEnrol,
    │                         useRuns, useRun, useRunSeries, useRunArtifacts, useEvalReport, useDemoSamples
    ├── mocks/fixtures/*.json CONTRACT COPY
    ├── mocks/handlers.ts     every endpoint; identify returns the fixture with a fresh query_id after 900 ms;
    │                         /media/* returns an SVG placeholder labelled with the path
    ├── mocks/browser.ts
    ├── components/ui/*       shadcn
    ├── components/layout/    AppSidebar, Header, StatusChips, MockBanner, PageHeader
    ├── features/investigate/ EvidencePanel, Dropzone, DemoPicker, FusionControls, PipelineCanvas, Lane, StageTile,
    │                         Connector, FusionNode, SearchNode, ResultsPanel, MatchCard, RegionBars, QualityStrip,
    │                         CompareDialog, BeforeAfter, usePipelineAnimation.ts
    ├── features/history/     HistoryTable, QueryDetailPage
    ├── features/gallery/     GalleryGrid, SubjectSheet, EnrolDialog
    ├── features/training/    RunPicker, KpiTiles, MetricChart, SampleScrubber, PlotGallery
    ├── features/evaluation/  ReportPicker, SystemsTable, CmcChart, RocChart, CellHeatmap, AblationChart, ReliabilityChart
    ├── features/system/      SystemPage
    └── lib/                  format.ts (IST dates, %, ms, cosine), chart-colors.ts, smoothing.ts
```

## Routes

`/` -> `/investigate`, `/queries/:id`, `/history`, `/gallery`, `/training`, `/training/:runId`, `/evaluation`,
`/evaluation/:name`, `/system`.

## Media URLs

The API returns root-relative paths (`/media/queries/...`). `mediaUrl(path)` prefixes `VITE_API_BASE` (empty in dev
because of the proxy). Never hard-code `localhost:8000` in components.
