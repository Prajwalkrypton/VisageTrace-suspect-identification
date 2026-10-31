# INSTRUCTIONS: how to work on VisageTrace (read this first, 10 minutes)

## 1. What you need to know in one minute

- We build a system that takes a forensic sketch and/or a CCTV frame and shows the 3 most likely people from a
  database, with every intermediate image animated on a dashboard. Read `docs/preface.md` for the full picture.
- Four areas, four owners: model (Pranav), backend (Monisha), frontend (Prajwal), database (Piyush).
- You never need the GPU, the dataset or trained weights. You work in mock mode against fixed contracts.
- Pranav integrates everything on Day 4.
- Every number and expected output is defined once in `docs/PROJECT_SPEC.md`. When two documents disagree, the spec
  wins; report the conflict in the Questions section of your area's log.

## 2. Setup (once)

1. Clone the repo. Install: Git, Python 3.11, Node 20+ (frontend), Docker Desktop (database and backend).
2. `cp .env.example .env` (Windows: `copy .env.example .env`).
3. Install Claude Code (or open the repo in Codex / Cursor). Start it in the repo root so it reads `CLAUDE.md`.

## 3. Your path through the docs

```
docs/
├── PROJECT_SPEC.md            what we build, every number, outputs, acceptance <- read (authoritative)
├── project_spec.yaml          the same numbers, machine-readable (checked by a script)
├── preface.md                 the plan, roles, expectations      <- read
├── INSTRUCTIONS.md            this file                         <- read
├── README.md                  index of every doc
├── status/                    PROGRESS (gates), DECISIONS, logs/<area>.md (run log, daily, questions)
├── master_phase_0/            repo skeleton + contracts (Pranav runs it once)
├── model/        backend/        frontend/        database/      one folder per area
│   ├── expectations.md        WHAT you must deliver and how it is judged   <- read before starting
│   └── phase_N_<name>/
│       ├── context/           what to build, why, exact specs (the agent reads these)
│       ├── material/          tested code and rules to copy in (do not rewrite)
│       ├── tests/validation.md  how the phase is checked
│       └── prompt_library.md  the prompts you paste, in order
├── integration/               Pranav, Day 4
└── final_testing/             Pranav, Day 4
```

## 4. Running a prompt (the loop)

1. Open `docs/<area>/phase_N_.../prompt_library.md`. Take the next prompt in order.
2. Switch the model if the prompt says so: in Claude Code type `/model opus` or `/model sonnet`.
3. Copy the text between the `~~~` fences and paste it into Claude Code. Do not paraphrase it.
4. Let it work. It reads the context and material files the prompt names, writes code, runs the phase tests.
5. It ends with a gate block: `=== GATE <id> : PASS | FAIL ===`.
   - PASS: review the diff (`git diff`), then commit YOUR folder yourself. Move to the next prompt.
   - FAIL: paste "Fix the failing checks and rerun the gate." once. If it fails again, write the gate block into
     the Questions section of your area's log (`docs/status/logs/<area>.md`) and tell Pranav. Do not skip ahead.
6. The agent appends a line to the Run log in your area's log file and updates your row in `docs/status/PROGRESS.md`.
   Check it did, and that it touched no other area's files.

If you prefer to code by hand or with another tool, fine: the phase is done when `tests/validation.md` passes and
`expectations.md` is met. The prompts are the fastest route, not the only one.

## 5. Rules that matter

- The agent never commits or pushes. You commit your own folder after a PASS. Commit message: the gate's suggestion.
- Only edit your folder. Contracts change only through Pranav (write in `DECISIONS.md` after approval).
- Never commit `dataset/`, `.env`, weights, `node_modules`.
- Pull before you start each day: `git pull --rebase`. Because folders are separate, conflicts should not happen.
  If one does, stop and ask.

## 6. Daily update (by 21:00 every day)

Add a block at the top of "Daily updates" in your area's log, `docs/status/logs/<area>.md`:

```
### 2026-11-01 <name>
Done: <prompt ids and gate result>
Today/next: <prompt ids>
Blocked: <none | what, and the QUESTIONS id>
```

## 7. Getting help

1. `docs/<area>/expectations.md` and the phase `context/` usually answer it.
2. `docs/master_phase_0/context/02_contracts.md` for anything about API shapes, stage keys, embeddings.
3. FAQ below.
4. The Questions section of your area's log, then message Pranav.

## 8. FAQ

### The backend needs the model, but I have no GPU.

`MODEL_MODE=mock`. The mock pipeline returns real images
(simple OpenCV transforms) and deterministic 512-d vectors with the exact same types as the real one.

### The frontend needs the backend, which is not ready.

`VITE_USE_MSW=true` in `frontend/.env`. MSW serves the
JSON fixtures from `src/mocks/fixtures/`.

### Docker says port 5433 is in use.

Change `POSTGRES_PORT` and `DATABASE_URL` in your `.env` only.

### Which Claude model?

Each prompt names one. Opus for training code and tricky logic, Sonnet for scaffolding,
UI and tests. Haiku only for tiny edits.

### Can I change a field name in the API?

No. Ask in your area's log (Questions). If agreed, Pranav updates the contract in
`docs/master_phase_0/material/contracts/` and both copies.

### Can I use Codex instead of Claude Code?

Yes. Tell it to read `CLAUDE.md` first, then paste the same prompt.

### What if the agent wants to run `git commit`?

Say no. That rule is in CLAUDE.md; remind it.

### The gate says PASS but something looks wrong.

Trust your eyes over the gate. Write it under Questions in your area's log.

### I finished early.

Pick an item from "stretch" in your `expectations.md`, or ask Pranav.
