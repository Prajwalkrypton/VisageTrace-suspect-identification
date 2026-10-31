# Backend Phase 2: validation

| Prompt | Check | Pass condition |
|---|---|---|
| B2.1 | error map | one test per row of the error map, body is ErrorResponse with request_id |
| B2.1 | db down | stop the db container: health = degraded, identify = 503 db_unavailable, no crash; restart recovers without restarting uvicorn |
| B2.1 | logging | one line per request with request_id and ms; no embeddings in logs |
| B2.2 | tests + coverage | pytest green, coverage >= 80% for app/ |
| B2.2 | contract keys | every fixture's key set matches the live response |
| B2.2 | performance | p95 identify < 1.5 s (mock); 5 parallel calls succeed |
| B2.2 | openapi | backend/openapi.json exported |
| B2.3 | README | all handover sections present; a teammate can start the API from it in under 5 minutes |
| B2.3 | no torch | `grep -r "import torch" backend/` finds nothing |
