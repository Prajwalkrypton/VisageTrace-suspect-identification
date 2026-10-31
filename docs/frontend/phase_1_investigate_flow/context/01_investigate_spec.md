# Investigate page specification

## Layout (>= 1440 px)

```
┌ Evidence (340) ─────────┐┌ Pipeline (flex) ─────────────────────────────────────────┐┌ Matches (380) ──────┐
│ Sketch   [dropzone]     ││ SKETCH  [input]──[aligned]──[GAN 1.0 photo]──┐            ││ #1 [photo] Subject  │
│ CCTV     [dropzone]     ││                                               ├─[Fusion]─[Search]│   cos 0.612 ▮▮▮▮▯   │
│ Demo case [select]      ││ CCTV    [input]──[GFPGAN]──[mask]──[GAN 2.0]─┘            ││   81% ▲ above thr.  │
│ Fusion  Auto|Manual|Adv ││ quality strip: sketch ▮▮▮▮▯ 0.78   cctv ▮▮▯▯▯ 0.52        ││   eyes ▮▮▮▮ ...     │
│ Top-k 3                 ││ timings: sketch 180 ms · cctv 411 ms · search 6 ms        ││   [✓][?][✗] Compare │
│ [ Run identification ]  │└───────────────────────────────────────────────────────────┘│ #2 ... #3 ...       │
└─────────────────────────┘                                                              └─────────────────────┘
```
(The ASCII icons only illustrate layout; the UI uses lucide icons: Check, HelpCircle, X, Columns2.)

## Evidence panel

- Two dropzones (react-dropzone): accept png/jpeg/webp, max 10 MB, one file each. Show a 96 px preview, file name,
  dimensions, Replace and Remove buttons. Reject with an inline message, not a toast.
- Demo case select from `useDemoSamples()`: picking one fetches both images as Blobs and fills the dropzones, and shows
  the condition badge (e.g. "mask / degraded") and the expected subject code (muted, mono) for the presenter.
- Fusion: toggle-group Auto | Manual | Advanced. Manual shows a slider "Sketch weight α" 0-1 step 0.05 (sends
  fusion=fixed). Advanced shows a select: quality, score, sketch only, cctv only. Auto sends fusion=auto.
- Top-k select 1-5 (default 3).
- Run button: disabled until one image is present; Ctrl/Cmd+Enter runs; shows a spinner and "Processing" while the
  mutation is pending.

## Pipeline canvas

- Two lanes (labels SKETCH and CCTV in small caps, muted). Tiles 120-140 px square, 8 px radius, 1 px border, label
  under the tile, ms badge (mono) top-right once revealed. Connectors: SVG lines between tiles, then both lanes join into
  the Fusion node and then the Search node.
- Fusion node: method name, α or mean gate, and a 10-bar mini histogram of `fusion.gate_hist` (bars in --chart-1).
  For "score" show the two weights. For a single lane show "single input".
- Search node: gallery size from health, search ms.
- Lane not provided: tiles render as dashed outlines with "Not provided".

## States and motion (see material/revealSchedule.ts and context/02_motion_spec.md)

| State | What the user sees |
|---|---|
| idle | empty tiles with dashed borders; Matches shows an empty state "Run an identification to see matches" |
| processing | input tiles show the local previews; every other tile shows a skeleton with the scan line; connectors animate a dash flow |
| revealing | tiles reveal in schedule order: image crossfades in (opacity 0 -> 1, blur 6px -> 0, scale 0.98 -> 1); ms badge fades in; fusion and search nodes fill; match cards slide up 8 px and fade in, staggered |
| done | everything static; "Replay" button in the canvas header reruns the reveal from the stored response |
| error | the canvas keeps the inputs; an Alert under the canvas shows the ErrorResponse detail; 422 no_face_detected highlights the offending tile in --danger |

## Matches panel

Per match card (shadcn card):
- rank badge (#1 larger), gallery photo 88 px (`mediaUrl(subject.photo_url)`), display name, subject code in mono,
  split badge.
- probability as the hero number (count-up from 0 over the card's reveal duration, `NN%`), cosine with a thin bar
  (0 to 1) and the threshold tick drawn on the bar at `threshold`.
- threshold badge: "Above threshold" (--match) or "Below threshold" (--caution).
- region scores: 5 horizontal mini bars (eyes, brows, nose, mouth, jaw) with values in mono.
- actions: Likely (Check), Unsure (HelpCircle), Not him (X) -> `useFeedback`; after the response, the list re-animates and
  a "Round N" badge appears in the panel header. Compare opens the CompareDialog.

## CompareDialog

Tabs: "Sketch -> Photo" (sketch_input vs sketch_photo), "CCTV -> Restored" (cctv_input vs cctv_restored),
"Query vs Match" (cctv_restored or sketch_photo vs the match photo). Each tab is a BeforeAfter slider: two stacked
images, a draggable vertical handle (pointer + keyboard arrows), labels in the corners. Optional toggle "Show regions"
draws the 5 region boxes (same proportions as the model's region definition) as thin outlines.

## Query detail page (/queries/:id)

Same three columns in read-only mode, loaded with `useQuery(id)`, Evidence panel shows the stored inputs, reveal runs
once on load, Replay available, feedback still works.
