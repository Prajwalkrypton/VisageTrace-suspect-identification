# Repository structure (target state after Master Phase 0)

Create exactly this. Folders marked (later) get filled by area phases; create them with a `.gitkeep` or a
README stub now so teammates see where their work goes.

```
<repo root>/
├── CLAUDE.md                      from docs/master_phase_0/material/required_files/CLAUDE.md
├── README.md                      from .../required_files/README.md
├── .gitignore                     from .../required_files/gitignore.template
├── .env.example                   from .../required_files/env.example
├── docker-compose.yml             from .../required_files/docker-compose.yml
├── docs/                          this documentation (already present)
├── dataset/                       NOT committed. Pranav drops CUHK data here (see below)
├── model/
│   ├── README.md                  stub: how to run model scripts, link to docs/model/
│   ├── pyproject.toml             package "visagetrace", editable install (pip install -e .)
│   ├── requirements-model.txt     from docs/model/phase_0_environment/material/
│   ├── visagetrace/
│   │   ├── __init__.py            MUST NOT import torch
│   │   ├── interface.py           from contracts/model_interface.py (MUST NOT import torch)
│   │   ├── paths.py               all repo paths in one place (later, Model Phase 0)
│   │   ├── data/  nets/  losses/  recog/  restore/  train/  eval/     (later)
│   │   ├── inference.py           RealPipeline (later, Model Phase 4)
│   │   └── export.py              (later, Model Phase 4)
│   ├── scripts/                   numbered CLIs, e.g. 00_check_env.py (later)
│   ├── configs/                   yaml configs (later)
│   ├── tests/                     pytest (later)
│   ├── runs/RUNS.md               run registry table header only
│   ├── reports/                   committed figures and REPORT.md files (later)
│   ├── weights/                   NOT committed (pretrained/, checkpoints)
│   └── export/manifest.json       placeholder {"model_version": "mock-0.1", "mode": "mock"}
├── backend/
│   ├── README.md                  stub, link to docs/backend/
│   ├── requirements.txt           fastapi, uvicorn[standard], pydantic>=2, pydantic-settings, python-multipart,
│   │                              psycopg[binary]>=3.1, psycopg-pool, pgvector, numpy, opencv-python-headless,
│   │                              pillow, httpx, pytest
│   └── app/
│       ├── __init__.py
│       └── schemas/contract.py    from contracts/api_schemas.py
├── frontend/
│   ├── README.md                  stub, link to docs/frontend/
│   └── src/api/types.ts           from contracts/api_types.ts  (rest of the app is created in Frontend Phase 0)
│   └── src/mocks/fixtures/*.json  from contracts/fixtures/
└── database/
    ├── README.md                  stub, link to docs/database/
    ├── requirements.txt           psycopg[binary]>=3.1, pgvector, numpy, opencv-python-headless, pyyaml, pandas
    ├── migrations/001_init.sql    from contracts/db_schema.sql
    ├── seed/  ingest/  scripts/  tests/     (later)
```

## dataset/ layout

Pranav places the raw CUHK files as `dataset/photos/` (188 photos) and `dataset/sketches/` (188 sketches),
or any similar layout (photos may also sit loose in `dataset/`). Model Phase 0.3 moves them into the final structure:

```
dataset/
├── raw/photos/            188 originals, never modified after this
├── raw/sketches/          188 originals
├── raw/inventory.csv      original path, new path, size, sha256
├── processed/             pairs.csv, canonical_template.json, aligned/{photos,sketches}/, qc/
├── splits/                splits.json, splits.md
├── cctv/                  synthetic CCTV (input/, occ_mask/, target/, cctv_manifest.csv, preview.jpg)
├── cctv_canonical/        GFPGAN-restored CCTV warped back to the canonical frame
├── external/              optional CelebAMask-HQ material
├── demo/                  curated demo inputs + demo_samples.json for the UI (Model Phase 4)
└── sanity_real/           optional real team photos with consent
```

## Ownership and merge safety

Each person only edits their folder. The only shared files are the contracts. That is what lets four people
work in parallel for three days and merge without conflicts.
