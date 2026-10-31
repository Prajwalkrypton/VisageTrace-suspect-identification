# Conformance on the merged repo (mock mode)

1. `git pull` everything. `git log --oneline -20` per folder to see what came in.
2. Contracts byte-identical to `docs/master_phase_0/material/contracts/`:
   `model/visagetrace/interface.py`, `backend/app/schemas/contract.py`, `frontend/src/api/types.ts`,
   `frontend/src/mocks/fixtures/*`, `database/migrations/001_init.sql` (later migrations may exist; list them).
   `python docs/master_phase_0/tests/check_structure.py --db $DATABASE_URL` must PASS, and
   `python docs/master_phase_0/tests/check_spec_consistency.py --repo .` must PASS (it also compares the code in
   model/, backend/, frontend/, database/ against the spec).
3. Fresh dev database: `python database/scripts/reset_dev.py`.
4. Each area's own suite: `pytest backend/tests`, `pytest database/tests`, `cd frontend && npm run build && npm run lint && npm run test`,
   `cd model && pytest tests`.
5. Mock end to end: backend on 8000 (MODEL_MODE=mock), frontend with `VITE_USE_MSW=false`. Run through Investigate with a
   demo case, History, Gallery, Training (MOCK runs), Evaluation (MOCK report), System. Note every defect with page,
   steps, expected, actual.
6. Fix or assign each defect. Re-run the failing suite.
