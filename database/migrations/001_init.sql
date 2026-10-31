-- =============================================================================
-- VisageTrace database contract  (PostgreSQL 16 + pgvector >= 0.7)
-- Owner: Piyush (database). Consumers: Monisha (backend), Pranav (model export, ingestion).
-- In the repo this becomes database/migrations/001_init.sql. Later changes go in NEW
-- numbered migration files; never edit an applied migration.
-- Embedding dimension is fixed at 512 (ArcFace). Cosine distance everywhere.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;          -- gen_random_uuid()

CREATE TABLE IF NOT EXISTS schema_migrations (
    version     TEXT PRIMARY KEY,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------- models
CREATE TABLE model_registry (
    model_version  TEXT PRIMARY KEY,                 -- e.g. 'mock-0.1', 'vt-2026.11.03-r1'
    mode           TEXT NOT NULL CHECK (mode IN ('mock', 'real')),
    recognizer     TEXT NOT NULL,                    -- e.g. 'arcface_w600k_r50'
    temperature    REAL NOT NULL DEFAULT 0.05,       -- softmax temperature for probabilities
    threshold      REAL NOT NULL DEFAULT 0.30,       -- cosine threshold at FAR = 1%
    is_active      BOOLEAN NOT NULL DEFAULT FALSE,
    notes          JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX model_registry_one_active ON model_registry (is_active) WHERE is_active;

-- ---------------------------------------------------------------- gallery
CREATE TABLE subjects (
    id            SERIAL PRIMARY KEY,
    subject_code  TEXT NOT NULL UNIQUE,               -- dataset identity id, e.g. 'f-005-01'
    display_name  TEXT NOT NULL,                      -- e.g. 'Subject 005' (no real names in this dataset)
    split         TEXT NOT NULL CHECK (split IN ('train', 'val', 'test', 'distractor', 'sanity', 'enrolled')),
    photo_path    TEXT NOT NULL,                      -- relative to GALLERY_ROOT
    attributes    JSONB NOT NULL DEFAULT '{}'::jsonb, -- display-only metadata (sex, notes); never used for ranking
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX subjects_split_idx ON subjects (split);

CREATE TABLE gallery_embeddings (
    id             SERIAL PRIMARY KEY,
    subject_id     INT  NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    model_version  TEXT NOT NULL REFERENCES model_registry(model_version) ON DELETE CASCADE,
    emb            vector(512) NOT NULL,
    quality        REAL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (subject_id, model_version)
);
CREATE INDEX gallery_emb_hnsw ON gallery_embeddings
    USING hnsw (emb vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX gallery_emb_model_idx ON gallery_embeddings (model_version);

-- ---------------------------------------------------------------- queries
CREATE TABLE queries (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_version   TEXT NOT NULL REFERENCES model_registry(model_version),
    fusion_method   TEXT NOT NULL CHECK (fusion_method IN ('gate', 'fixed', 'quality', 'score', 'sketch_only', 'cctv_only')),
    alpha           REAL,
    has_sketch      BOOLEAN NOT NULL,
    has_cctv        BOOLEAN NOT NULL,
    e_sketch        vector(512),
    e_cctv          vector(512),
    e_fused         vector(512),                      -- NULL only for fusion_method = 'score'
    stage_paths     JSONB NOT NULL DEFAULT '{}'::jsonb,  -- {stage_key: relative media path}
    branch_info     JSONB NOT NULL DEFAULT '{}'::jsonb,  -- qualities, gate histogram, etc.
    timings_ms      JSONB NOT NULL DEFAULT '{}'::jsonb,
    CHECK (has_sketch OR has_cctv)
);
CREATE INDEX queries_created_idx ON queries (created_at DESC);

CREATE TABLE query_results (
    query_id         UUID NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    round            INT  NOT NULL DEFAULT 0,          -- 0 = first search, 1.. = after feedback
    rank             INT  NOT NULL CHECK (rank >= 1),
    subject_id       INT  NOT NULL REFERENCES subjects(id),
    cosine           REAL NOT NULL,
    probability      REAL NOT NULL,
    above_threshold  BOOLEAN NOT NULL,
    region_scores    JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (query_id, round, rank)
);

CREATE TABLE feedback (
    id          SERIAL PRIMARY KEY,
    query_id    UUID NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    subject_id  INT  NOT NULL REFERENCES subjects(id),
    label       SMALLINT NOT NULL CHECK (label IN (-1, 0, 1)),   -- -1 not him, 0 unsure, 1 likely
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX feedback_query_idx ON feedback (query_id);

-- ---------------------------------------------------------------- training telemetry
CREATE TABLE train_runs (
    run_id       TEXT PRIMARY KEY,                     -- folder name under model/runs/
    phase        TEXT NOT NULL,                        -- 'M2', 'M3', 'M4', 'T0', ...
    title        TEXT NOT NULL DEFAULT '',
    started_at   TIMESTAMPTZ,
    config       JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary      JSONB NOT NULL DEFAULT '{}'::jsonb,   -- best_epoch, best metrics
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE train_metrics (                         -- epoch-level, long format
    run_id  TEXT NOT NULL REFERENCES train_runs(run_id) ON DELETE CASCADE,
    epoch   INT  NOT NULL,
    metric  TEXT NOT NULL,                             -- column name from epochs.csv
    value   DOUBLE PRECISION,
    PRIMARY KEY (run_id, epoch, metric)
);

CREATE TABLE train_steps (                           -- step-level, long format, every 10th step is enough
    run_id  TEXT NOT NULL REFERENCES train_runs(run_id) ON DELETE CASCADE,
    step    INT  NOT NULL,
    metric  TEXT NOT NULL,
    value   DOUBLE PRECISION,
    PRIMARY KEY (run_id, step, metric)
);

CREATE TABLE run_artifacts (
    run_id  TEXT NOT NULL REFERENCES train_runs(run_id) ON DELETE CASCADE,
    kind    TEXT NOT NULL CHECK (kind IN ('plot', 'sample', 'gif', 'report', 'json')),
    name    TEXT NOT NULL,
    path    TEXT NOT NULL,                             -- relative to RUNS_ROOT
    PRIMARY KEY (run_id, name)
);

CREATE TABLE eval_reports (
    name        TEXT PRIMARY KEY,                      -- 'baselines', 'val_final', 'test_final', 'ablations'
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    payload     JSONB NOT NULL
);

-- ---------------------------------------------------------------- functions
-- The backend calls ONLY these functions and the views below for reads on the gallery.

CREATE OR REPLACE FUNCTION active_model_version() RETURNS TEXT
LANGUAGE sql STABLE AS $$
    SELECT model_version FROM model_registry WHERE is_active LIMIT 1
$$;

-- Top-k by cosine for one query vector.
CREATE OR REPLACE FUNCTION search_gallery(
    q vector(512),
    k INT DEFAULT 3,
    p_model_version TEXT DEFAULT NULL,
    p_splits TEXT[] DEFAULT NULL                       -- NULL = whole gallery
) RETURNS TABLE (subject_id INT, subject_code TEXT, display_name TEXT, split TEXT,
                 photo_path TEXT, cosine REAL)
LANGUAGE sql STABLE AS $$
    SELECT s.id, s.subject_code, s.display_name, s.split, s.photo_path,
           (1 - (g.emb <=> q))::REAL AS cosine
    FROM gallery_embeddings g
    JOIN subjects s ON s.id = g.subject_id
    WHERE g.model_version = COALESCE(p_model_version, active_model_version())
      AND (p_splits IS NULL OR s.split = ANY (p_splits))
    ORDER BY g.emb <=> q
    LIMIT k
$$;

-- All gallery cosines for one query (needed to compute softmax probabilities).
CREATE OR REPLACE FUNCTION gallery_cosines(
    q vector(512),
    p_model_version TEXT DEFAULT NULL,
    p_splits TEXT[] DEFAULT NULL
) RETURNS TABLE (subject_id INT, cosine REAL)
LANGUAGE sql STABLE AS $$
    SELECT g.subject_id, (1 - (g.emb <=> q))::REAL
    FROM gallery_embeddings g JOIN subjects s ON s.id = g.subject_id
    WHERE g.model_version = COALESCE(p_model_version, active_model_version())
      AND (p_splits IS NULL OR s.split = ANY (p_splits))
$$;

-- Score-level fusion (method 'score'): weighted sum of two cosines, exact scan.
CREATE OR REPLACE FUNCTION search_gallery_score(
    q_sketch vector(512),
    q_cctv vector(512),
    w_sketch DOUBLE PRECISION DEFAULT 0.5,
    k INT DEFAULT 3,
    p_model_version TEXT DEFAULT NULL,
    p_splits TEXT[] DEFAULT NULL
) RETURNS TABLE (subject_id INT, subject_code TEXT, display_name TEXT, split TEXT,
                 photo_path TEXT, cosine REAL)
LANGUAGE sql STABLE AS $$
    SELECT s.id, s.subject_code, s.display_name, s.split, s.photo_path,
           (w_sketch * (1 - (g.emb <=> q_sketch)) + (1 - w_sketch) * (1 - (g.emb <=> q_cctv)))::REAL AS cosine
    FROM gallery_embeddings g
    JOIN subjects s ON s.id = g.subject_id
    WHERE g.model_version = COALESCE(p_model_version, active_model_version())
      AND (p_splits IS NULL OR s.split = ANY (p_splits))
    ORDER BY 6 DESC
    LIMIT k
$$;

-- ---------------------------------------------------------------- views
CREATE OR REPLACE VIEW v_query_history AS
SELECT q.id, q.created_at, q.model_version, q.fusion_method, q.has_sketch, q.has_cctv,
       r.subject_id AS top1_subject_id, s.subject_code AS top1_subject_code,
       s.display_name AS top1_display_name, r.cosine AS top1_cosine, r.probability AS top1_probability,
       r.above_threshold AS top1_above_threshold,
       (SELECT count(*) FROM feedback f WHERE f.query_id = q.id) AS feedback_count
FROM queries q
LEFT JOIN query_results r ON r.query_id = q.id AND r.rank = 1
     AND r.round = (SELECT max(round) FROM query_results r2 WHERE r2.query_id = q.id)
LEFT JOIN subjects s ON s.id = r.subject_id;

CREATE OR REPLACE VIEW v_gallery_stats AS
SELECT m.model_version, m.mode, m.is_active, count(g.id) AS embeddings,
       count(DISTINCT s.split) AS splits
FROM model_registry m
LEFT JOIN gallery_embeddings g ON g.model_version = m.model_version
LEFT JOIN subjects s ON s.id = g.subject_id
GROUP BY m.model_version, m.mode, m.is_active;

INSERT INTO schema_migrations (version) VALUES ('001_init') ON CONFLICT DO NOTHING;
