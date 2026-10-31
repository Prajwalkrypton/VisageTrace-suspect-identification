# System QA, demo, sign-off

## QA checklist (real mode, run_dev.py)

| Area | Check |
|---|---|
| Investigate | each of the 12 demo cases runs; animation order correct; 3 matches with real photos; Compare works; feedback round 2 |
| Inputs | sketch only, CCTV only, both; png, jpg, webp; a phone photo of a printed sketch; a 4000 px image (resize ok, < 10 MB) |
| Errors | blank image -> 422 shown on the right tile; gif -> 415 message; backend stopped -> error state, recovers after restart |
| History | the runs above listed; detail replays |
| Gallery | 188 real subjects; split filter; enrol a teammate's photo (with consent) and find them with a CCTV-like phone photo |
| Training | GAN 1.0, GAN 2.0, fusion runs; every tab; samples scrubber; plots open |
| Evaluation | baselines, val_final, test_final, ablations; CIs visible in the systems table (add a column if missing) |
| System | health real, version, threshold |
| Performance | identify p95 < 3 s; page loads < 2 s; no console errors |
| Browsers | Chrome and Edge (or Firefox) at 1920x1080 and 1366x768 |

## Demo script (8 minutes)

1. (30 s) Problem and pipeline diagram (README mermaid).
2. (2 min) Investigate: demo case with a mask + blur CCTV and its sketch. Narrate the stages as they animate: GFPGAN,
   occlusion mask, restored face, sketch to photo, fusion gate, top 3. Open Compare.
3. (1 min) Same person, CCTV only, then sketch only: show how fusion changes the ranking and confidence.
4. (1 min) Feedback: reject a wrong candidate, show round 2.
5. (2 min) Training page: GAN 1.0 curves, D outputs, train vs val gap, samples scrubber.
6. (1.5 min) Evaluation: test_final table with CIs, per-cell heatmap, ablations; one honest limitation.

Pick the demo cases from T0.1 per-person results so they include one clear success and one instructive failure.

## Sign-off (docs/status/SIGNOFF.md)

Table of every gate (area, prompt, result, date), headline test numbers with CIs, known limitations, open issues,
the commit hash of the demo state, and the four names with their areas.
