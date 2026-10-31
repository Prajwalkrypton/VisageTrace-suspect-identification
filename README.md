# VisageTrace

GAN-driven suspect identification from a forensic sketch and a CCTV frame.
Deep Learning EL project, R.V. College of Engineering.

![VisageTrace pipeline](docs/master_phase_0/material/required_files/assets/pipeline.svg)

Paper: "Investigating the Efficacy of Forensic Facial Reconstructions: A Dual Approach Using Sketches and CCTV Images".

```
 sketch ──► align ──► GAN 1.0 (pix2pix U-Net + attention) ──► photo ──► ArcFace ──► e_s ─┐
                                                                                        ├─► gated fusion ─► pgvector search ─► Top 3
 CCTV ───► detect ──► GFPGAN (StyleGAN2 prior) ──► GAN 2.0 (de-occlusion) ──► ArcFace ─► e_c ─┘
```

## Repository

| Folder | Owner | What lives here |
|---|---|---|
| `model/` | Pranav | data prep, GAN training, evaluation, export, `RealPipeline` |
| `backend/` | Monisha | FastAPI service, model adapter, media storage |
| `frontend/` | Prajwal | React + TypeScript + shadcn/ui dashboard |
| `database/` | Piyush | Postgres + pgvector schema, migrations, seeds, telemetry ingestion |
| `docs/` | everyone | phase plans, prompts, contracts, status logs |
| `dataset/` | Pranav, not committed | CUHK photos and sketches, generated CCTV, splits |

## Quick start (mock mode, no GPU needed)

```bash
cp .env.example .env
docker compose up -d db                                  # Postgres 16 + pgvector on port 5433
cd database && python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && python scripts/migrate.py && python seed/seed_mock.py
cd ../backend && python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && uvicorn app.main:app --reload --port 8000
cd ../frontend && npm install && npm run dev             # http://localhost:5173
```

Real mode (coordinator laptop, after Model Phase 4): see `docs/integration/`.

## Working on this repo

1. Read `docs/INSTRUCTIONS.md` (10 minutes).
2. Open `docs/<your area>/expectations.md`, then run the prompts in `docs/<your area>/phase_*/prompt_library.md` in order.
3. Post your daily update and questions in your area's log, `docs/status/logs/<area>.md`.
4. Nobody's AI agent commits or pushes. Humans commit their own folder after the gate says PASS.

## Status

See `docs/status/PROGRESS.md` and `docs/status/logs/`.

## Licences and data

CUHK Face Sketch Database: research use. InsightFace ArcFace weights: non-commercial research only.
GFPGAN: Apache 2.0. The dataset is never committed.
