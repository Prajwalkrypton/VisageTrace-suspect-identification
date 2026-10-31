# Integration: expectations (Pranav, Day 4)

Inputs: the four areas handed over (all gates PASS in PROGRESS.md), the frozen model export (M5.3).
Output: one repository that runs the full system on the GPU laptop with the real model, real gallery and real training
telemetry, started by one command, verified end to end.

| Phase | Folder | Prompts | Time |
|---|---|---|---|
| 0 Contract conformance on the merged repo (still mock) | `phase_0_contract_check` | I0.1 | 30 min |
| 1 Real model, real gallery, real telemetry | `phase_1_real_model` | I1.1, I1.2 | 60 min |
| 2 End-to-end tests, one-command run, README | `phase_2_e2e_run` | I2.1, I2.2 | 60 min |

Rules during integration:
- Fix integration bugs in the owning folder, smallest possible change, and tell the owner (they may be on call).
- Contracts do not change on Day 4. If something truly needs it, log it in DECISIONS.md first.
- The test split is still untouched: integration checks plumbing, latency and UI, not accuracy.
