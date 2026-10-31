# Backend rules

1. Response models: every route declares `response_model=` with a class from `app/schemas/contract.py`.
2. Field names are snake_case and identical to the contract. Never rename in the backend.
3. Errors only through `ApiError`; handlers produce `ErrorResponse` with a `request_id` (uuid4 hex, also returned in
   the `X-Request-ID` header).
4. The database is accessed only through `app/db/repo/*`. Gallery search uses `search_gallery`,
   `search_gallery_score` and `gallery_cosines`; history uses `v_query_history`. Inserts into `queries`,
   `query_results`, `feedback`, `subjects`, `gallery_embeddings` are plain SQL in the repo modules.
5. Never import torch, torchvision or anything from `visagetrace` except `visagetrace.interface`.
6. Settings come only from `app/config.py`. No `os.environ` reads elsewhere.
7. Embeddings go to Postgres as numpy float32 arrays with `register_vector` (pgvector.psycopg). Never format vectors
   into SQL strings by hand.
8. Every write path is one transaction (`with conn.transaction():`).
9. Time stamps are timezone-aware UTC in the DB; the frontend formats to IST.
10. Keep `def` (sync) routes for anything that calls the pipeline; async routes only for pure I/O.
