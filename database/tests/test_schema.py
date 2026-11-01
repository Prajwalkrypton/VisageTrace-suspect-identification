"""
D0.2 schema tests: constraints, functions, views.
Every test uses planted unit vectors and explicit casts.
"""

import numpy as np
import psycopg
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit(dim: int = 512, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _insert_model(conn, version: str = "test-0.1", active: bool = False) -> str:
    conn.execute(
        """
        INSERT INTO model_registry (model_version, mode, recognizer, is_active)
        VALUES (%s, 'mock', 'test-recognizer', %s)
        ON CONFLICT (model_version) DO UPDATE SET is_active = EXCLUDED.is_active
        """,
        (version, active),
    )
    return version


def _insert_subject(conn, code: str, split: str = "test") -> int:
    row = conn.execute(
        """
        INSERT INTO subjects (subject_code, display_name, split, photo_path)
        VALUES (%s, %s, %s, 'placeholder.jpg')
        ON CONFLICT (subject_code) DO UPDATE SET subject_code = EXCLUDED.subject_code
        RETURNING id
        """,
        (code, f"Subject {code}", split),
    ).fetchone()
    return row[0]


def _insert_embedding(conn, subject_id: int, model_version: str, emb: np.ndarray) -> None:
    conn.execute(
        """
        INSERT INTO gallery_embeddings (subject_id, model_version, emb)
        VALUES (%s, %s, %s::vector)
        ON CONFLICT (subject_id, model_version) DO UPDATE SET emb = EXCLUDED.emb
        """,
        (subject_id, model_version, emb.tolist()),
    )


# ---------------------------------------------------------------------------
# D0.2 :: constraints
# ---------------------------------------------------------------------------

class TestConstraints:
    def test_invalid_split_rejected(self, db_conn):
        with pytest.raises(psycopg.errors.CheckViolation):
            with db_conn.transaction():
                db_conn.execute(
                    """
                    INSERT INTO subjects (subject_code, display_name, split, photo_path)
                    VALUES ('c-bad-split', 'Bad', 'invalid_split', 'x.jpg')
                    """
                )

    def test_second_active_model_rejected(self, db_conn):
        _insert_model(db_conn, "active-v1", active=True)
        with pytest.raises(psycopg.errors.UniqueViolation):
            with db_conn.transaction():
                db_conn.execute(
                    """
                    INSERT INTO model_registry (model_version, mode, recognizer, is_active)
                    VALUES ('active-v2-dup', 'mock', 'test-rec', TRUE)
                    """
                )

    def test_feedback_label_2_rejected(self, db_conn):
        mv = "fb-test-model"
        _insert_model(db_conn, mv, active=False)
        subj_id = _insert_subject(db_conn, "c-fb-subj")
        # Need a query to hang the feedback on
        q_id = db_conn.execute(
            """
            INSERT INTO queries (model_version, fusion_method, has_sketch, has_cctv)
            VALUES (%s, 'sketch_only', TRUE, FALSE)
            RETURNING id
            """,
            (mv,),
        ).fetchone()[0]
        with pytest.raises(psycopg.errors.CheckViolation):
            with db_conn.transaction():
                db_conn.execute(
                    "INSERT INTO feedback (query_id, subject_id, label) VALUES (%s, %s, 2)",
                    (q_id, subj_id),
                )

    def test_query_neither_input_rejected(self, db_conn):
        mv = "neither-input-model"
        _insert_model(db_conn, mv, active=False)
        with pytest.raises(psycopg.errors.CheckViolation):
            with db_conn.transaction():
                db_conn.execute(
                    """
                    INSERT INTO queries (model_version, fusion_method, has_sketch, has_cctv)
                    VALUES (%s, 'sketch_only', FALSE, FALSE)
                    """,
                    (mv,),
                )

    def test_cascade_delete_subject_removes_embeddings(self, db_conn):
        mv = "cascade-test-model"
        _insert_model(db_conn, mv, active=False)
        subj_id = _insert_subject(db_conn, "c-cascade-subj")
        emb = _unit(seed=99)
        _insert_embedding(db_conn, subj_id, mv, emb)

        count_before = db_conn.execute(
            "SELECT count(*) FROM gallery_embeddings WHERE subject_id = %s", (subj_id,)
        ).fetchone()[0]
        assert count_before == 1

        db_conn.execute("DELETE FROM subjects WHERE id = %s", (subj_id,))
        count_after = db_conn.execute(
            "SELECT count(*) FROM gallery_embeddings WHERE subject_id = %s", (subj_id,)
        ).fetchone()[0]
        assert count_after == 0


# ---------------------------------------------------------------------------
# D0.2 :: functions
# ---------------------------------------------------------------------------

class TestFunctions:
    @pytest.fixture(autouse=True)
    def _setup_gallery(self, db_conn):
        """Plant 5 unit vectors; target is seed=1 which is unique and close to query seed=1."""
        self.mv = "fn-test-model"
        # Deactivate any currently active model before inserting a new active one
        db_conn.execute("UPDATE model_registry SET is_active = FALSE WHERE is_active = TRUE")
        _insert_model(db_conn, self.mv, active=True)

        self.subjects = []
        for i in range(5):
            sid = _insert_subject(db_conn, f"fn-subj-{i:03d}", split="test")
            emb = _unit(seed=i)
            _insert_embedding(db_conn, sid, self.mv, emb)
            self.subjects.append(sid)

        self.target_emb = _unit(seed=1)  # subject at index 1 has seed=1

    def test_search_gallery_top1_correct(self, db_conn):
        rows = db_conn.execute(
            "SELECT subject_id, cosine FROM search_gallery(%s::vector, %s::int)",
            (self.target_emb.tolist(), 1),
        ).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == self.subjects[1]
        assert abs(rows[0][1] - 1.0) < 1e-5

    def test_search_gallery_split_filter(self, db_conn):
        # All test subjects; if we filter for 'train' (none inserted) we get 0 rows
        rows = db_conn.execute(
            "SELECT subject_id FROM search_gallery(%s::vector, 5::int, %s, %s::text[])",
            (self.target_emb.tolist(), self.mv, ["train"]),
        ).fetchall()
        assert len(rows) == 0

    def test_gallery_cosines_returns_every_row(self, db_conn):
        rows = db_conn.execute(
            "SELECT subject_id, cosine FROM gallery_cosines(%s::vector, %s)",
            (self.target_emb.tolist(), self.mv),
        ).fetchall()
        assert len(rows) == 5

    def test_search_gallery_score_ranks_planted_pair(self, db_conn):
        # Two distinct unit vectors (seed 1 and seed 2); subject[1] should rank first
        # for sketch, subject[2] should rank first for cctv
        q_sketch = _unit(seed=1)
        q_cctv = _unit(seed=2)
        # With w_sketch=0.5, the top-2 should be subjects[1] and subjects[2]
        rows = db_conn.execute(
            """
            SELECT subject_id FROM search_gallery_score(
                %s::vector, %s::vector, 0.5::float8, 2::int, %s
            )
            """,
            (q_sketch.tolist(), q_cctv.tolist(), self.mv),
        ).fetchall()
        returned_ids = {r[0] for r in rows}
        assert self.subjects[1] in returned_ids
        assert self.subjects[2] in returned_ids

    def test_active_model_version(self, db_conn):
        result = db_conn.execute("SELECT active_model_version()").fetchone()[0]
        assert result == self.mv


# ---------------------------------------------------------------------------
# D0.2 :: views
# ---------------------------------------------------------------------------

class TestViews:
    def test_v_query_history_shows_latest_round_top1(self, db_conn):
        mv = "view-test-model"
        _insert_model(db_conn, mv, active=False)
        subj_id = _insert_subject(db_conn, "v-subj-001")

        q_id = db_conn.execute(
            """
            INSERT INTO queries (model_version, fusion_method, has_sketch, has_cctv)
            VALUES (%s, 'sketch_only', TRUE, FALSE)
            RETURNING id
            """,
            (mv,),
        ).fetchone()[0]

        # Round 0: rank 1 = subj_id
        db_conn.execute(
            """
            INSERT INTO query_results (query_id, round, rank, subject_id, cosine, probability, above_threshold)
            VALUES (%s, 0, 1, %s, 0.9, 0.8, TRUE)
            """,
            (q_id, subj_id),
        )

        # Round 1: rank 1 = same subj_id but new round
        db_conn.execute(
            """
            INSERT INTO query_results (query_id, round, rank, subject_id, cosine, probability, above_threshold)
            VALUES (%s, 1, 1, %s, 0.95, 0.85, TRUE)
            """,
            (q_id, subj_id),
        )

        row = db_conn.execute(
            "SELECT top1_cosine FROM v_query_history WHERE id = %s", (q_id,)
        ).fetchone()
        assert row is not None
        assert abs(row[0] - 0.95) < 1e-5  # latest round's cosine

    def test_v_gallery_stats_counts_per_model(self, db_conn):
        mv = "stats-test-model"
        _insert_model(db_conn, mv, active=False)
        s1 = _insert_subject(db_conn, "gs-subj-001", split="train")
        s2 = _insert_subject(db_conn, "gs-subj-002", split="val")
        _insert_embedding(db_conn, s1, mv, _unit(seed=10))
        _insert_embedding(db_conn, s2, mv, _unit(seed=11))

        row = db_conn.execute(
            "SELECT embeddings, splits FROM v_gallery_stats WHERE model_version = %s", (mv,)
        ).fetchone()
        assert row is not None
        assert row[0] == 2
        assert row[1] == 2
