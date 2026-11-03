# VisageTrace Frontend Dashboard

**Author:** Prajwal (Frontend Developer)  
**Stack:** Vite 6 + React 19 + TypeScript (Strict) + Tailwind CSS v4 + shadcn zinc theme  
**Target Device Viewports:** 1440×900 (primary target), 1920×1080 (full HD), 1024×768 (tablet landscape)

---

## 1. Overview & Architecture

VisageTrace is a forensic-grade dual-lane suspect identification dashboard designed for cross-modal biometrics:
- **Lane A (Forensic Sketch):** High-level feature synthesis via GAN 1.0 sketch-to-photo pipeline.
- **Lane B (Degraded CCTV Frame):** Face restoration & de-occlusion via GAN 2.0 and GFPGAN.
- **Learned Gated Fusion:** Multi-head attention gating combining sketch and CCTV embeddings into a unified probe representation.
- **Top-k Gallery Verification:** Cosine distance metric over pgvector gallery embeddings with interactive human investigator feedback (`Likely`, `Unsure`, `Not Him`) for real-time re-ranking.

---

## 2. Quickstart & Run Modes

### Mock Mode (Default)
In development, the frontend runs standalone with [Mock Service Worker (MSW v2)](https://mswjs.io/) intercepting all 14 API endpoints:
```bash
cd frontend
npm install
npm run dev -- --port 5180
```
Open [http://localhost:5180](http://localhost:5180) in your browser.  
*(Note: Port 5180 is explicitly configured because Windows Hyper-V / WSL reserves ports 5080–5179).*

### Live Backend Mode
To connect to Monisha's FastAPI backend running on port 8000:
1. Create a `.env.local` file in `frontend/`:
   ```env
   VITE_API_BASE=http://localhost:8000
   ```
2. Start the dev server:
   ```bash
   npm run dev -- --port 5180
   ```
MSW automatically disables itself whenever `VITE_API_BASE` is configured, routing typed requests directly to the FastAPI server.

---

## 3. Environment Variables

| Variable | Type | Default | Description |
|---|---|---|---|
| `VITE_API_BASE` | string | `""` | Base URL for FastAPI backend. If empty, MSW intercepts requests. |

---

## 4. Key Scripts

```bash
npm run dev          # Start local Vite development server
npm run build        # Typecheck with tsc -b and create optimized production bundle
npm run lint         # Run ESLint across entire codebase (zero errors, zero warnings)
npm test             # Run Vitest test runner (npx vitest run for single pass)
```

---

## 5. Page Map & Feature Suite

### 1. `/investigate` (Evidence & Pipeline Visualizer)
- **Evidence Panel:** Dual dropzones for forensic sketch and CCTV frame (10MB max limit, drag-and-drop, inline rejection). Includes a demo case picker and fusion method selector (`Gated`, `Equal`, `Sketch-only`, `CCTV-only`, `Quality-weighted`).
- **Pipeline Stage Visualizer:** Real-time step-by-step reveal schedule with animated canvas connector wires (`Lane A`, `Lane B`, `Fusion Node`, `Search Node`).
- **Results Panel:** Top-k ranked match cards with animated entry, 5 facial region similarity bars (`Brows`, `Eyes`, `Nose`, `Mouth`, `Jaw`), cosine threshold badges, interactive feedback buttons (`Likely`, `Unsure`, `Not him`), and a 3-tab before/after comparison dialog (Slider, Overlay, Diff).

### 2. `/history` (Audit Log)
- Server-paginated data table (20 per page) tracking past investigations.
- Displays IST timestamps with exact relative tooltips, input modality icons, fusion method badges, and top-1 candidate preview.
- Direct row navigation to `/queries/:id` for full forensic replay.

### 3. `/gallery` (Enrolled Subject Management)
- High-density responsive card grid (48 subjects per page).
- Split tabs (`All`, `Train`, `Val`, `Test`, `Enrolled`) and a 250ms debounced search bar.
- Read-only subject attribute sheet and a multipart enrolment dialog (`POST /api/subjects`).

### 4. `/training` & `/training/:runId` (Telemetry Dashboard)
- Grouped `RunPicker` (M2 GAN 1.0, M3 GAN 2.0, M4 Fusion) and hyperparameter summary strip.
- 4 KPI cards: Best Val Rank-1, Val Rank-3, Val AUC, and Val Identity Cosine (with delta vs first eval).
- **10 Dedicated Telemetry Tabs:**
  1. *Overview:* Identification accuracy (Rank-1, Rank-3), identity cosine distance, generator loss.
  2. *Generator:* Adversarial, L1, VGG perceptual, ID, and NCE losses with dual-axis loss weight trajectories.
  3. *Discriminator:* D losses and D(real)/D(fake) mean predictions with a shaded 0.85 overconfidence warning band.
  4. *Quality:* SSIM, LPIPS perceptual distance, and PSNR.
  5. *Verification:* AUC, AP, F1, Precision, Recall, Balanced Accuracy.
  6. *Mask (GAN 2.0):* Segmentation IoU, Dice, and F1.
  7. *Samples:* 2 fps interactive epoch sample scrubber with slider and `progress.gif` player.
  8. *Plots:* Masonry plot gallery with full-resolution lightbox dialog and direct PNG download.
  9. *Anomalies:* Anomaly detection event log.
  10. *Config:* Monospace hyperparameter tables by section and one-click "Copy as YAML" button.

### 5. `/evaluation` & `/evaluation/:name` (Model Benchmarks)
- Benchmark matrix across 8 CCTV degradation cells (`Occlusion × Quality`).
- Sortable `SystemsTable` with best-in-column bold emphasis, 95% bootstrap confidence intervals, and McNemar statistical significance testing.
- Multi-system CMC curve (Ranks 1–20) and log-scale ROC curve (FAR 10⁻⁴ to 1.0).
- 4×2 degradation heatmap with detection rates, ablation comparisons, and calibration reliability diagram.

### 6. `/system` (Engine Diagnostics)
- Health diagnostics card: API status, pgvector database connectivity, model mode (`mock`/`real`), model version, gallery size, identification threshold, and calibration temperature.
- Network infrastructure and documentation links.

---

## 6. Directory Structure

```
frontend/
├── public/                     # Static assets & MSW worker script (mockServiceWorker.js)
├── src/
│   ├── api/                    # Typed API client, TanStack Query hooks, and types.ts contract
│   ├── components/             # Reusable atomic UI & layout components
│   │   ├── feedback/           # EmptyState, ErrorBanner
│   │   ├── layout/             # AppSidebar, Header, StatusChips, MockBanner
│   │   └── ui/                 # shadcn UI components (button, card, dialog, table, tabs, etc.)
│   ├── features/               # Feature-based route modules
│   │   ├── investigate/        # Investigation flow, pipeline animation, match cards, compare dialog
│   │   ├── history/            # HistoryTable, QueryDetailPage
│   │   ├── gallery/            # GalleryGrid, SubjectSheet, EnrolDialog
│   │   ├── training/           # MetricChart, RunPicker, SampleScrubber, PlotGallery, ConfigTab
│   │   ├── evaluation/         # SystemsTable, CmcChart, RocChart, CellHeatmap, ReliabilityChart
│   │   └── system/             # SystemPage health diagnostics
│   ├── lib/                    # Utilities: smoothing.ts (EMA), format.ts, utils.ts
│   ├── mocks/                  # MSW v2 handlers and fixture data
│   ├── App.tsx                 # Root application wrapper
│   ├── routes.tsx              # React Router v7 configuration with route-level code splitting
│   └── index.css               # Dark zinc theme tokens and CSS variables
└── tests/                      # Setup & test infrastructure (vitest.setup.ts)
```

---

## 7. Contract Safety & Schema Parity

The API contract interface file:
```
frontend/src/api/types.ts
```
**CRITICAL RULE:** Do NOT modify `frontend/src/api/types.ts` manually! It is synchronized byte-for-byte with the backend Pydantic models.  
- **Expected SHA-256:** `586513598BE2719360A79A861DB374BA3A90B5C17BEFD40CE9FF028B43E05E96`
- When contract updates occur upstream, copy the updated file directly from `docs/master_phase_0/material/contracts/types.ts` and run `npm run build` to verify type conformance.

---

## 8. Build Performance & Production Bundle Metrics

Production build compiles in ~30 seconds with route-level code splitting:
- **Core Index Bundle:** ~899 kB (`dist/assets/index-*.js`)
- **Telemetry Charts (Recharts):** ~367 kB (`dist/assets/LineChart-*.js`, dynamically loaded)
- **Training Dashboard:** ~39 kB (`dist/assets/TrainingDashboard-*.js`, dynamically loaded)
- **Evaluation Dashboard:** ~45 kB (`dist/assets/EvaluationPage-*.js`, dynamically loaded)
- **Styles:** ~112 kB (`dist/assets/index-*.css`)
