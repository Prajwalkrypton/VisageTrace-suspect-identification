# Integration Phase 1: real model (Pranav, Day 4)

---

## I1.1 Backend on the real model

Model: Opus. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/integration/phase_1_real_model/context/01_real_mode.md (Environment, Real-mode smoke).
Install backend requirements into the model venv, set the real-mode .env values, start the backend, and run the
real-mode smoke steps for health, demo samples, one identify call and latency. Run the backend test suite with
MODEL_MODE=real; tests that only make sense with the mock (e.g. the uniform-image NoFaceDetected hook, deterministic
vectors) must be marked mock-only with a pytest marker in backend/tests instead of being deleted; list them.
Record backend peak VRAM (nvidia-smi during 5 calls).
Gate: I1.1 rows.
~~~

---

## I1.2 Real gallery and real telemetry

Model: Sonnet. Expected: 20 min.

~~~
Follow CLAUDE.md. Read docs/integration/phase_1_real_model/context/01_real_mode.md (Data swap).
Execute steps 1-5 in order, printing row counts after each. Then open the frontend against the backend and screenshot
Investigate (after one demo run), Training (GAN 1.0 run), Evaluation (val_final) into docs/status/integration/.
Gate: I1.2 rows.
~~~
