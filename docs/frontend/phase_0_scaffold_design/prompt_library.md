# Frontend Phase 0: scaffold, design system, shell, API client (Prajwal, Day 1)

Setup once: Node 20+ and npm. Start Claude Code in the repo root.

---

## F0.1 Vite + TypeScript + Tailwind + shadcn

Model: Sonnet. Expected: 25 min.

~~~
Follow CLAUDE.md. Read docs/frontend/expectations.md and docs/frontend/phase_0_scaffold_design/context/01_stack_and_structure.md.
frontend/ already contains src/api/types.ts and src/mocks/fixtures/ (contract copies). Keep them byte-identical.
1. Scaffold a Vite react-ts app in a temporary folder and move its files into frontend/ without touching the two
   contract paths. Enable TypeScript strict. Add the @ path alias and the dev proxy (/api and /media to
   http://localhost:8000) in vite.config.ts.
2. Install and initialise Tailwind and shadcn/ui following shadcn's current official Vite instructions (base colour zinc,
   CSS variables). Add the components listed in docs/frontend/phase_0_scaffold_design/context/02_design_system.md.
3. Install: motion, recharts (if shadcn chart did not), @tanstack/react-query, @tanstack/react-table, react-router,
   react-dropzone, msw, lucide-react, geist (or @fontsource/geist-sans + geist-mono), vitest, @testing-library/react,
   @testing-library/jest-dom, jsdom.
4. Scripts: dev, build, preview, lint, test. frontend/.env.example per the structure doc.
Gate: F0.1 rows (include the sha256 comparison of the contract files).
~~~

---

## F0.2 Design system and app shell

Model: Opus (design quality matters here). Expected: 40 min.

~~~
Follow CLAUDE.md. Read docs/frontend/phase_0_scaffold_design/context/02_design_system.md completely; it is binding.
1. Theme: merge docs/frontend/phase_0_scaffold_design/material/theme-tokens.css into the shadcn CSS file (use the
   @theme block for Tailwind v4 or the config note for v3). Dark default, shadcn zinc variables. Geist Sans/Mono, tabular numbers globally for .num and table cells.
2. Layout: AppSidebar (shadcn sidebar, collapsible, items and icons per the spec), Header (breadcrumb + StatusChips
   wired to useHealth later; static for now), MockBanner, PageHeader. Routes from the structure doc with placeholder
   pages using PageHeader + an empty state.
3. Loading/empty/error state components (Skeleton layouts, EmptyState, ErrorAlert showing detail + request_id).
4. Take a screenshot at 1440x900 (Playwright or the browser) of /investigate and /training, check them against the
   "Do not" list, fix violations, and attach the screenshot paths in the gate.
Gate: F0.2 rows.
~~~

---

## F0.3 API client, hooks, MSW

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/master_phase_0/context/02_contracts.md, src/api/types.ts and every fixture.
1. src/api/client.ts: typed request helpers (getJSON, postJSON, postMultipart), ApiError carrying ErrorResponse,
   mediaUrl(). src/api/hooks.ts: every hook listed in the structure doc with sensible staleTime; useIdentify is a
   mutation; useFeedback invalidates the query detail.
2. MSW: start from docs/frontend/phase_0_scaffold_design/material/handlers.reference.ts (type-checked against msw v2
   and the contract) and complete it. Handlers for every endpoint in the contract table returning fixtures (identify: fresh uuid query_id, 900 ms
   delay; feedback: round + 1 with results reordered; subjects/queries: paginate the fixture lists; /media/*: SVG
   placeholder 256x256 with the file name). Run `npx msw init public --save` to create public/mockServiceWorker.js. Start the worker in main.tsx only when
   VITE_USE_MSW=true.
3. Wire StatusChips and MockBanner to useHealth.
4. Tests: client error mapping, a hook test with MSW node server.
Gate: F0.3 rows.
~~~
