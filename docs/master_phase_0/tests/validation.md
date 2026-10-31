# Master Phase 0: validation

Run from the repo root after MP0.1 to MP0.3:

```bash
python docs/master_phase_0/tests/check_structure.py
docker compose up -d db
python docs/master_phase_0/tests/check_structure.py --db postgresql://visage:visage@localhost:5433/visagetrace
```

| # | Check | How | Pass condition |
|---|---|---|---|
| 1 | Five top-level folders + local dataset/ | checker | all present |
| 2 | Required root files are byte-identical copies | checker (sha256) | identical |
| 3 | Contracts copied into model/backend/frontend/database | checker | identical |
| 4 | Fixtures copied for MSW | checker | identical |
| 5 | `.gitignore` excludes dataset, .env, weights | checker | yes |
| 6 | CLAUDE.md no-commit rule present | checker | yes |
| 7 | `visagetrace.interface` imports with torch blocked; mock identify returns 7 stages and a unit 512-d vector | checker subprocess | yes |
| 8 | Backend contract validates fixtures | checker subprocess | yes |
| 9 | Status files exist | checker | yes |
| 10 | DB schema applies, pgvector present | checker `--db` | yes |
| 11 | `git status` shows only new files, nothing committed by the agent | `git status`, `git log -1` | no agent commit |
| 12 | Every folder README links to its docs folder | read | yes |
| 13 | Spec consistency | `python docs/master_phase_0/tests/check_spec_consistency.py` | `RESULT: PASS` |

Master Phase 0 is PASS when the structure checker prints `RESULT: PASS` in both runs, the spec checker passes, and
checks 11 and 12 hold.
Then Pranav commits and pushes the skeleton, and shares the repo link and `docs/INSTRUCTIONS.md` with the team.
