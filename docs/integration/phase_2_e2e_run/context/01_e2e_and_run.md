# End-to-end tests and one-command run

## API end to end (material/e2e_check.py)

Runs against a live backend in either mode: health, demo samples, identify for each demo case (contract validation,
every stage image and gallery photo fetchable, probabilities ordered), latency p50/p95, history, detail, feedback
removing a rejected top-1, error codes (400, 415), runs, series, artifacts. It never scores accuracy.

## UI end to end (Playwright, frontend/e2e/)

`visagetrace.spec.ts` against the real backend: open /investigate, pick the first demo case, run, wait for 3 match cards
(timeout 15 s), open Compare, give "Not him" feedback and see Round 2, open History and the first row, open Training
and check a chart renders, open Evaluation and check the systems table has rows. Save a trace and a video.

## One-command run (material/run_dev.py)

Repo root `run_dev.py`: starts the db container, waits for healthy, migrates, starts backend and frontend with
interleaved prefixed logs, stops both on Ctrl+C. Real mode on the GPU laptop: `python run_dev.py --backend-venv model/.venv`.

## README (root) final update

Architecture diagram (mermaid version of the pipeline), quick start mock, real mode, `run_dev.py`, links to each area
README, results summary table (filled after T0), screenshots, team and roles, licences.
