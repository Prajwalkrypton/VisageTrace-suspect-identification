# backend/

FastAPI service, model adapter, and media storage. Owned by Monisha (backend).

This folder contains the REST API that sits between the frontend and the model. It accepts sketch and CCTV uploads, calls the model pipeline (mock or real via `MODEL_MODE`), runs pgvector gallery search, stores query results, and serves media files. Runs on port 8000.

See [docs/backend/](../docs/backend/) for phase plans, prompts, and validation checklists.
