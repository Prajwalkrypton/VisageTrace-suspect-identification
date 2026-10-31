# status: who writes what

| File | Written by | Contents |
|---|---|---|
| `PROGRESS.md` | each owner, ONLY their own area's table (agents update their row after every gate) | gate status of every prompt |
| `logs/coordinator.md` | Pranav | run log, daily updates, questions for Master Phase 0, integration, final testing |
| `logs/model.md` | Pranav | same, for model phases |
| `logs/backend.md` | Monisha | same, for backend phases |
| `logs/frontend.md` | Prajwal | same, for frontend phases |
| `logs/database.md` | Piyush | same, for database phases |
| `DECISIONS.md` | Pranav only | contract, split, metric and architecture decisions |

Splitting the logs by area means four people (and their agents) never append to the same file, so pulls and pushes
merge without conflicts. Rows in `PROGRESS.md` sit in separate sections per area and are only edited by that area's
owner, which git merges cleanly.

Questions: write in your own log's Questions section and message the person. Cross-area questions that affect a
contract go to Pranav, who records the outcome in `DECISIONS.md`.
