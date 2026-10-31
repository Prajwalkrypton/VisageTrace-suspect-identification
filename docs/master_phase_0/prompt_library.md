# Master Phase 0: prompt library (Pranav, Day 0 evening, about 45 minutes)

Goal: an empty-but-correct repository skeleton that four people can work in from tomorrow morning without
conflicts, with every contract in place and mock mode working.

Before MP0.1: create the repo folder, put this `docs/` folder inside it, run `git init` (or clone your empty GitHub
repo), create `dataset/` and drop the CUHK files into `dataset/photos/` and `dataset/sketches/`.
Start Claude Code in the repo root. Recommended model for this phase: Sonnet (`/model sonnet`). It is file copying
and scaffolding, not research.

Every prompt ends with the gate block from CLAUDE.md. Do not start the next prompt until the gate says PASS.

---

## MP0.1 Root files and folder skeleton

Model: Sonnet. Expected: 10 min.

~~~
Read docs/master_phase_0/context/01_repo_structure.md and docs/master_phase_0/material/required_files/CLAUDE.md.

Create the repository skeleton exactly as described in 01_repo_structure.md:
1. Copy these files byte for byte (no edits) from docs/master_phase_0/material/required_files/:
   CLAUDE.md -> ./CLAUDE.md, README.md -> ./README.md, gitignore.template -> ./.gitignore,
   env.example -> ./.env.example, docker-compose.yml -> ./docker-compose.yml.
   Then copy .env.example to .env (it stays untracked).
2. Create the folders model/, backend/, frontend/, database/ and every subfolder listed in the structure with a
   .gitkeep where the folder would otherwise be empty. Do not create dataset/ subfolders; dataset/ already exists.
3. Create stub READMEs: model/README.md, backend/README.md, frontend/README.md, database/README.md. Each has a title,
   one paragraph saying what the folder is for and who owns it (from docs/master_phase_0/context/03_team_timeline.md),
   and a link to its docs folder (docs/model/, docs/backend/, ...). No other content.
4. model/runs/RUNS.md with only this header:
   | run_id | phase | best_epoch | val_rank1 | val_rank3 | val_auc | notes |
   |---|---|---|---|---|---|---|
5. model/export/manifest.json: {"model_version": "mock-0.1", "mode": "mock"}

Do not install anything. Do not run git commit.
Finish with the gate block. Checks: root files identical (compare with sha256 via python), folders exist,
READMEs link correctly, Run log line appended to docs/status/logs/coordinator.md.
~~~

---

## MP0.2 Contracts and mock mode

Model: Sonnet. Expected: 15 min.

~~~
Read docs/master_phase_0/context/02_contracts.md and every file in docs/master_phase_0/material/contracts/.

1. Copy byte for byte:
   contracts/model_interface.py -> model/visagetrace/interface.py
   contracts/api_schemas.py     -> backend/app/schemas/contract.py   (also create backend/app/__init__.py and
                                                                        backend/app/schemas/__init__.py, empty)
   contracts/api_types.ts       -> frontend/src/api/types.ts
   contracts/fixtures/*.json    -> frontend/src/mocks/fixtures/
   contracts/db_schema.sql      -> database/migrations/001_init.sql
   docs/model/phase_0_environment/material/requirements-model.txt -> model/requirements-model.txt
2. model/visagetrace/__init__.py: only `__version__ = "0.1.0"`. It must NOT import torch or any submodule.
3. model/pyproject.toml: setuptools build, project name "visagetrace", version 0.1.0, python >=3.10,
   packages = find under "visagetrace". No dependencies listed (the venv is built from requirements-model.txt).
4. backend/requirements.txt and database/requirements.txt with exactly the packages listed in 01_repo_structure.md
   (lower bounds only, no pins).
5. Create a throwaway venv OUTSIDE the repo folders (e.g. ~/.vt-check) with numpy, opencv-python-headless and
   pydantic>=2 and pyyaml, and use it to run: python docs/master_phase_0/tests/check_structure.py and
   python docs/master_phase_0/tests/check_spec_consistency.py
   Fix every FAIL that is caused by the skeleton. Do not edit contract files to make checks pass.

Do not run git commit. Finish with the gate block (include the checker's RESULT line and counts).
~~~

---

## MP0.3 Status board and team handover files

Model: Sonnet. Expected: 10 min.

~~~
Read docs/INSTRUCTIONS.md and docs/status/*.md.

1. Confirm docs/status/README.md, PROGRESS.md, DECISIONS.md and logs/{coordinator,model,backend,frontend,database}.md
   exist (they ship with the docs).
   In PROGRESS.md fill today's date in the header and set MP0.1 and MP0.2 to their real gate result.
2. Start the database: docker compose up -d db. Wait until healthy (docker compose ps). Then run
   python docs/master_phase_0/tests/check_structure.py --db postgresql://visage:visage@localhost:5433/visagetrace
   using the same throwaway venv plus psycopg[binary]. If Docker is not installed, report Blocked and tell me to
   install Docker Desktop; do not try to install Postgres natively.
3. Run git status and list what would be committed. Make sure dataset/, .env and any venv are NOT in that list.
4. Print a short message I can paste to the team (5 lines max): repo link placeholder, "read docs/INSTRUCTIONS.md",
   their expectations file path, their first prompt id, and the rule that daily updates and questions go in their own
   docs/status/logs/<area>.md.

Do not run git commit. Finish with the gate block.
~~~

---

## MP0.4 Gate review (Pranav, 5 min, no agent)

1. `python docs/master_phase_0/tests/check_structure.py --db ...` prints `RESULT: PASS`.
2. `git status` is clean of dataset and secrets.
3. Commit and push yourself: `git add -A && git commit -m "Master Phase 0: skeleton, contracts, mock mode" && git push`.
4. Send the team message from MP0.3. Then start `docs/model/phase_0_environment/prompt_library.md`.
