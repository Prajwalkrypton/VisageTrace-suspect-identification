# Backend: expectations (Monisha)

## What you build

A FastAPI service in `backend/` that implements every endpoint in
`docs/master_phase_0/context/02_contracts.md`, talks to Postgres only through the SQL functions and views Piyush
ships, and talks to the model only through `visagetrace.interface.get_pipeline(MODEL_MODE)`.

You work in mock mode the whole time. On Day 4 Pranav flips `MODEL_MODE=real` on his laptop; if your code respects
the contracts, nothing else changes.

## Placeholders you must keep working

| Placeholder | Mock behaviour | Real behaviour (Integration) |
|---|---|---|
| `MODEL_MODE=mock` | `MockPipeline`: deterministic vectors, OpenCV stage images, ~120 ms per stage | `RealPipeline` from `model/export/` |
| `GALLERY_ROOT` | `database/seed/placeholder_photos/` | `dataset/processed/aligned/photos/` |
| `DEMO_ROOT` | `backend/media/demo_mock/` made by `scripts/make_mock_demo.py` | `dataset/demo/` |
| active model row | `mock-0.1` (T 0.05, threshold 0.30) | `vt-...` from the export manifest |
| runs/eval data | mock run ingested by Piyush | real runs ingested from `model/runs/` |

## Definition of done

- All endpoints implemented, responses validate against `app/schemas/contract.py`, errors use `ErrorResponse`.
- `pytest backend/tests` green against the docker database seeded with the mock export.
- `POST /api/identify` in mock mode: p95 under 1.5 s with both images (mostly the mock's sleep).
- Stage images saved and served; history, detail and feedback round-trip; feedback changes the ranking.
- No import of torch anywhere in `backend/`. No SQL that bypasses the contract functions for gallery search.
- `backend/README.md` "How to run" and `backend/openapi.json` exported.
- Handover by Tue 3 Nov 18:00.

## Phases

| Phase | Folder | Prompts |
|---|---|---|
| 0 Scaffold, config, model adapter, media | `phase_0_scaffold` | B0.1, B0.2 |
| 1 DB layer and every endpoint | `phase_1_api_core` | B1.1 - B1.4 |
| 2 Errors, logging, tests, performance, handover | `phase_2_hardening` | B2.1 - B2.3 |

## Stretch

Server-sent events for stage progress (keep the JSON endpoint as is); `/api/identify` request idempotency key;
rate limiting per IP.
