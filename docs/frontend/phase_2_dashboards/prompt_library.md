# Frontend Phase 2: dashboards (Prajwal, Day 2 - Day 3)

The MSW fixtures contain one run with 5 epoch-level series. Extend the MSW handler for /api/runs/:id/series so it
returns every metric named in context/01_pages_spec.md (generate smooth plausible curves in the handler, labelled MOCK
in the run title) so every tab has data during development.

---

## F2.1 History and Gallery

Model: Sonnet. Expected: 45 min.

~~~
Follow CLAUDE.md. Read docs/frontend/phase_2_dashboards/context/01_pages_spec.md (History, Gallery) and the design
system. Build HistoryTable (server pagination), GalleryGrid, SubjectSheet, EnrolDialog. Vitest: pagination math, search
debounce, enrol form validation.
Gate: F2.1 rows.
~~~

---

## F2.2 Training dashboard

Model: Opus. Expected: 60 min.

~~~
Follow CLAUDE.md. Read docs/frontend/phase_2_dashboards/context/01_pages_spec.md (Training),
docs/model/shared/metrics_and_plots.md (what each metric means) and docs/model/shared/training_protocol.md section 4.
1. Extend the MSW series handler with every metric listed in the Training tab table (MOCK curves).
2. Build RunPicker, the hyperparameter strip and Config tab (useRun -> RunDetail), KpiTiles, MetricChart (smoothing via lib/smoothing.ts EMA, log-y, legend toggles, shared tooltip,
   optional secondary axis), SampleScrubber, PlotGallery with lightbox, Anomalies tab.
3. Vitest for EMA smoothing and for MetricChart hiding absent series.
Gate: F2.2 rows.
~~~

---

## F2.3 Evaluation and System pages

Model: Sonnet. Expected: 45 min.

~~~
Follow CLAUDE.md. Read docs/frontend/phase_2_dashboards/context/01_pages_spec.md (Evaluation, System) and the eval
report payload in docs/model/shared/metrics_and_plots.md. Extend the eval fixture handler to return a full payload
(several systems with cmc/roc arrays, per_cell_rank1, ablations, calibration; MOCK note) and build ReportPicker,
SystemsTable, CmcChart, RocChart (log x), CellHeatmap, AblationChart, ReliabilityChart, SystemPage.
Gate: F2.3 rows.
~~~
