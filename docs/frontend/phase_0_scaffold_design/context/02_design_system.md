# Design system (binding)

## Character

Forensic workstation. Calm, dark, information-dense, precise. Numbers are first-class: tabular figures, monospace
codes, units always shown. Colour carries meaning, never decoration.

## Do not (these make it look AI-generated)

- No gradients on backgrounds, text or buttons. No glassmorphism, glow, neon, blur panels.
- No purple-to-blue hero sections, no hero section at all. The app opens on the working screen.
- No emoji anywhere. Icons only from lucide-react, 16 px in UI, 14 px in dense tables.
- No marketing copy ("Unlock the power of..."). Labels are short nouns: "Evidence", "Pipeline", "Matches".
- No rounded-3xl cards, no giant drop shadows, no bouncing or spring-overshoot animations.
- No placeholder lorem ipsum, no stock illustrations.

## Theme (dark by default; shadcn base colour "zinc", CSS variables)

| Token | Use | Value |
|---|---|---|
| background | app | zinc-950 `#09090b` |
| card | panels | zinc-900 `#18181b`, border zinc-800 `#27272a`, radius 8 px |
| muted-foreground | secondary text | zinc-400 `#a1a1aa` |
| foreground | primary text | zinc-50 `#fafafa` |
| primary | actions, focus ring, series 1 | blue-500 `#3b82f6` |
| match | above threshold, success | emerald-500 `#10b981` |
| caution | below threshold, low quality | amber-500 `#f59e0b` |
| danger | errors, "not him" | rose-500 `#f43f5e` |
| chart series | in order | `#3b82f6`, `#f59e0b`, `#10b981`, `#f43f5e`, `#a78bfa`, `#22d3ee`, `#a1a1aa` |
| heatmap | sequential | zinc-800 -> blue-500 (0 -> 1), text switches to dark above 0.6 |

Define the semantic tokens (`--match`, `--caution`, `--danger`, `--chart-1..7`) as CSS variables next to shadcn's and
expose them in Tailwind; components never use raw hex.

## Type and spacing

- Geist Sans 14 px base, 13 px in tables, 12 px captions; Geist Mono for subject codes, run ids, ms, cosines.
- `font-variant-numeric: tabular-nums` on every number.
- 4 px spacing grid; page padding 24 px; card padding 16 px; gaps 12-16 px.

## Layout

- Collapsible left sidebar (shadcn `sidebar`): 240 px, icon-only 56 px. Items: Investigate, History, Gallery,
  Training, Evaluation, System. Footer: model version chip.
- Header 56 px: breadcrumb left; right: status chips "Model mock-0.1" (amber outline when mock, emerald when real),
  "DB" with a dot, "Gallery 188"; nothing else.
- Investigate: three columns at >= 1440 px (Evidence 340 px | Pipeline flexible | Matches 380 px); at 1024-1439 px
  Evidence and Pipeline on top, Matches below.

## Components to use

button, card, badge, tabs, table, dialog, sheet, slider, select, toggle-group, tooltip, sonner, skeleton, progress,
separator, scroll-area, dropdown-menu, command, popover, chart, alert, breadcrumb, sidebar, input, label, pagination.

## States

Every data view has loading (skeletons shaped like the content), empty (one line + one action), and error (alert
with the ErrorResponse `detail` and `request_id` in mono) states.
