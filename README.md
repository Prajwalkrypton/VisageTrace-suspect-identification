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
| `dataset/` | Pranav, partly committed | aligned gallery photos/sketches, splits, demo set, test samples (the raw dataset and the training CCTV set are not committed) |

## Run it on your laptop (real model)

Everything needed to run the trained model is in this repo, except the large weight files, which two scripts
download. You do **not** need the full dataset: the 188 aligned gallery photos, the demo set and ready-made test
images are committed.

### 0. Install these first

| Tool | Version | Notes |
|---|---|---|
| Git | any | |
| Python | **3.11** | 3.12+ will not work with basicsr/gfpgan |
| Node.js | 18 or newer | for the dashboard |
| Docker Desktop | any | runs Postgres + pgvector; start it before step 4 |
| NVIDIA GPU | optional | without one everything runs on CPU, just slower (a few seconds per query) |

You also need about 3 GB of free disk and an internet connection for the first setup.

All commands below are for **Windows PowerShell**. On macOS/Linux use `cp` instead of `copy`,
`python3.11` instead of `py -3.11`, and `source .venv/bin/activate` instead of `.venv\Scripts\activate`.

### 1. Clone and copy the settings

```powershell
git clone https://github.com/pvjambur/VisageTrace_Project.git
cd VisageTrace_Project
copy .env.real .env
copy frontend\.env.real frontend\.env
```

`.env.real` holds the real-mode settings (no secrets in it: the database password is the local Docker one).
`.env` itself is git-ignored so your local edits never conflict with a pull.

### 2. Create the Python environment (one venv for model + backend + database)

```powershell
cd model
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip wheel setuptools
```

Install PyTorch. **Pick one line**:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
(NVIDIA GPU) or

```powershell
pip install torch torchvision
```
(CPU only, or macOS). Then the rest, **in this order** (the order matters):

```powershell
pip install -r requirements-model.txt
pip install --no-deps facenet-pytorch==2.6.0
pip install --no-build-isolation basicsr==1.4.2
pip install --no-deps gfpgan==1.3.8
pip install -e .
python scripts/02_fix_basicsr.py
pip install -r ../backend/requirements.txt
```

### 3. Download the weights (about 1.1 GB, once)

Still inside `model/` with the venv active:

```powershell
python scripts/01_download_pretrained.py
python scripts/01b_download_trained.py
```

The first gets the frozen third-party models (YuNet, GFPGAN v1.4, ArcFace) from their official sources. The second
gets our two trained generators from the
[GitHub Release](https://github.com/pvjambur/VisageTrace_Project/releases/tag/weights-vt-2026.11.04-r1) and checks
their sha256. Both must end with `RESULT: PASS` (in the first script only the `GFPGANv1.4`, `buffalo_l` and `yunet`
lines matter for running the app; a WARN on the facexlib helpers is fine).

### 4. Test the model

```powershell
python -m pytest tests -v
```

Expected: `test_package`, `test_sketch_data` and `test_real_pipeline` pass. `test_deocc` is **skipped** on purpose
(it needs the 500 MB training CCTV set, which is not committed). `test_real_pipeline` loads the full trained pipeline
and runs it on two validation people, so it is the real end-to-end check of the model; the first run takes a minute.

### 5. Start the database and load the gallery

Make sure Docker Desktop is running, then from the repo root:

```powershell
cd ..
docker compose up -d db
cd database
python scripts/migrate.py
python seed/seed_from_export.py --export ../model/export
cd ..
```

This loads the 188 gallery people and their embeddings (`model/export/gallery/`) into Postgres.

### 6. Install the dashboard

```powershell
cd frontend
npm install
cd ..
```

### 7. Run everything

From the repo root, with the model venv active:

```powershell
python run_dev.py --backend-venv model/.venv
```

Open <http://localhost:5173>. The backend API docs are at <http://localhost:8000/docs>. `Ctrl+C` stops everything.
The first query is slower: GFPGAN downloads two small helper models into `backend/gfpgan/weights/` the first time.

### 8. Try it

- **Investigate page, demo picker**: built-in cases from `dataset/demo/` (easy and hard CCTV for 12 people), one click each.
- **Investigate page, upload**: your own pair. `dataset/test_samples/` has 12 people, each with a `sketch.png` and 8
  CCTV frames from easy (`c1_none_clean`) to hardest (`c8_both_degraded`, mask + sunglasses + blur). Upload a sketch
  and a CCTV frame **from the same folder**; the top match should be that folder's name. See
  `dataset/test_samples/README.md`.
- **Training, Evaluation, Gallery, How it works pages**: curves, plots and metrics from the three runs behind the shipped model
  (`model/runs/`).

### What is committed and what is not

| Committed | Not committed (and why) |
|---|---|
| `model/export/` manifest, calibration, fusion gate, gallery embeddings | `g_sketch_ema.pth`, `g_deocc_ema.pth`: over GitHub's 100 MB limit, in the Release |
| `dataset/processed/aligned/` 188 photos + sketches, `canonical_template.json`, `pairs.csv` | `dataset/raw/`, `dataset/cctv*/` training images (about 1.2 GB) |
| `dataset/splits/`, `dataset/demo/`, `dataset/test_samples/` | pretrained third-party weights: downloaded from their official sources |
| `dataset/cctv/val/input/` + `cctv_manifest.csv` (used by `test_real_pipeline`) | training checkpoints and sample images of every run (about 21 GB) |
| `model/runs/` for the 3 runs in the shipped model (logs, plots, eval; no checkpoints) | |

So you can run, test and demo the model, but not retrain it.

### Troubleshooting

| Problem | Fix |
|---|---|
| `py -3.11` not found | install Python 3.11 from python.org and tick "Add to PATH" |
| `ModuleNotFoundError: torchvision.transforms.functional_tensor` | run `python scripts/02_fix_basicsr.py` inside `model/` |
| `torch.cuda.is_available()` is False on a GPU laptop | `pip uninstall torch torchvision`, then reinstall with the `--index-url` line |
| `database did not become healthy` | Docker Desktop is not running, or port 5433 is taken |
| port 8000 is taken | `python run_dev.py --backend-venv model/.venv --backend-port 8010` |
| backend says a weight file is missing | re-run step 3; both scripts skip files that are already correct |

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

Mock mode returns fake but well-formed results, for frontend/backend work without any model files.
Real mode: see "Run it on your laptop" above, and `docs/integration/`.

## Working on this repo

1. Read `docs/INSTRUCTIONS.md` (10 minutes).
2. Open `docs/<your area>/expectations.md`, then run the prompts in `docs/<your area>/phase_*/prompt_library.md` in order.
3. Post your daily update and questions in your area's log, `docs/status/logs/<area>.md`.
4. Nobody's AI agent commits or pushes. Humans commit their own folder after the gate says PASS.

## Status

See `docs/status/PROGRESS.md` and `docs/status/logs/`.

## Licences and data

CUHK Face Sketch Database: research use. InsightFace ArcFace weights: non-commercial research only.
GFPGAN: Apache 2.0. Only the processed subset listed above is committed, for research and course use;
the raw CUHK files are never committed.
