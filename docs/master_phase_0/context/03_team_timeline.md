# Team, timeline and dependencies

| Person | Area | Machine | Works in |
|---|---|---|---|
| Pranav | coordinator, model training, integration, final testing | laptop with CUDA GPU (6 GB) | `model/`, integration |
| Monisha | backend (FastAPI) | any laptop | `backend/` |
| Prajwal | frontend (React + TS + shadcn/ui) | any laptop | `frontend/` |
| Piyush | database (Postgres + pgvector) | any laptop with Docker | `database/` |

## Calendar (IST)

| Day | Date | Pranav | Monisha | Prajwal | Piyush |
|---|---|---|---|---|---|
| 0 | Sat 31 Oct (evening) | Master Phase 0, push skeleton; Model 0.1 env | clone, read docs | clone, read docs | clone, read docs |
| 1 | Sun 1 Nov | Model 0 + Model 1 (data, CCTV, baselines) | Backend 0 + 1 | Frontend 0 + start 1 | Database 0 + 1 |
| 2 | Mon 2 Nov | Model 2 (GAN 1.0 train), start Model 3 | Backend 1 + 2 | Frontend 1 + 2 | Database 1 + 2, help backend |
| 3 | Tue 3 Nov | Model 3 (GAN 2.0) + Model 4 (fusion, export) | handover by 18:00 | Frontend 3, handover by 18:00 | handover by 18:00 |
| 4 | Wed 4 Nov | Model 5 buffer (morning), Integration 0-2, Final testing 0-1 | on call for fixes | on call for fixes | on call for fixes |

## Dependency rules

- Backend, frontend and database depend ONLY on the contracts, never on trained weights. Mock mode covers them.
- Frontend can run with no backend (`VITE_USE_MSW=true`, MSW serves the fixtures).
- Backend needs a database: Piyush delivers Database Phase 0 (schema + mock seed) by Day 1 midday; until then
  Monisha runs `docker compose up -d db`, applies `001_init.sql` and uses the seed from Database Phase 1 once ready.
- Real model only enters at Integration Phase 1, on Pranav's laptop.

## Handover definition (end of Day 3)

Each area: all its phase gates PASS in `docs/status/PROGRESS.md`, code pushed to its folder by its owner,
a "How to run" section in its folder README, and no open question in its `docs/status/logs/<area>.md` without an answer.
