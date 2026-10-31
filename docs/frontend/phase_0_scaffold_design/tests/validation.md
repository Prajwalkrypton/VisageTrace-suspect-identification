# Frontend Phase 0: validation

| Prompt | Check | Pass condition |
|---|---|---|
| F0.1 | build | `npm run build` and `npm run lint` pass with strict TS |
| F0.1 | contract files untouched | `src/api/types.ts` and `src/mocks/fixtures/*` byte-identical to docs contracts |
| F0.1 | shadcn | components.json present, base colour zinc, CSS variables on |
| F0.2 | shell | sidebar (collapsible), header with status chips, all routes render a PageHeader placeholder |
| F0.2 | tokens | semantic tokens --match/--caution/--danger/--chart-1..7 defined and used; `grep -rE "#[0-9a-fA-F]{6}" src/features src/components/layout` finds nothing |
| F0.2 | design rules | screenshot at 1440x900 reviewed against the "Do not" list; no violations |
| F0.3 | MSW | with VITE_USE_MSW=true every hook returns fixture data; /media/* shows SVG placeholders |
| F0.3 | proxy | with VITE_USE_MSW=false and the backend running, /api/health works through the proxy |
| F0.3 | client errors | a 422 fixture surfaces as ApiError with code and detail |
| F0.3 | tests | vitest runs; client and hooks tests pass |
