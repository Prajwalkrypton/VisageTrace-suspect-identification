# Database Phase 0: validation

| Prompt | Check | Pass condition |
|---|---|---|
| D0.1 | runner | `migrate.py --status` lists 001 pending on an empty DB; `migrate.py` applies it; second run says "up to date" |
| D0.1 | reset | `migrate.py --reset --yes` drops and re-applies; refuses without --yes |
| D0.1 | docker | `docker compose up -d db` healthy; pgvector extension version printed |
| D0.2 | constraints | tests: invalid split rejected; second active model rejected; feedback label 2 rejected; query with neither input rejected; cascade delete subject -> embeddings |
| D0.2 | functions | search_gallery top-1 correct on a planted vector; split filter; gallery_cosines returns every row; search_gallery_score ranks a planted pair first and second; active_model_version |
| D0.2 | views | v_query_history shows the latest round's top-1; v_gallery_stats counts per model |
| D0.2 | test runner | `pytest database/tests -q` green; tests create and drop their own database (or schema) so they never touch dev data |
