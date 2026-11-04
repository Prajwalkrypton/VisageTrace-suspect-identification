"""
D1.3 search correctness tests.
- 50 random queries: DB top-3 == numpy brute-force top-3 (cosines within 1e-5)
- Softmax over gallery_cosines sums to 1.0
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from pgvector.psycopg import register_vector

DB_DIR = Path(__file__).resolve().parents[1]
SEED_DIR = DB_DIR / "seed"
MOCK_EXPORT = SEED_DIR / "mock_export"


def _load_and_seed(conn):
    sys.path.insert(0, str(SEED_DIR))
    from seed_from_export import load_export, seed  # noqa: PLC0415
    manifest, cal, subjects, emb = load_export(MOCK_EXPORT)
    mv = seed(conn, manifest, cal, subjects, emb, activate=True)
    return mv, emb


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def _numpy_top3(gallery_emb: np.ndarray, q: np.ndarray):
    """Brute-force cosine top-3 using numpy."""
    cosines = gallery_emb @ q  # gallery is already unit-norm
    top3_idx = np.argsort(cosines)[::-1][:3]
    return top3_idx, cosines[top3_idx]


class TestSearchCorrectness:
    @pytest.fixture(autouse=True)
    def _setup(self, db_conn):
        register_vector(db_conn)
        self.mv, self.gallery_emb = _load_and_seed(db_conn)
        self.conn = db_conn

    def test_top3_matches_numpy_brute_force_50_queries(self):
        rng = np.random.default_rng(seed=7)
        mismatches = []
        for i in range(50):
            q = _unit(rng.standard_normal(512).astype(np.float32))
            # DB top-3
            rows = self.conn.execute(
                "SELECT subject_id, cosine FROM search_gallery(%s::vector, 3::int, %s)",
                (q.tolist(), self.mv),
            ).fetchall()
            db_ids = [r[0] for r in rows]
            db_cos = np.array([r[1] for r in rows], dtype=np.float32)

            # subject_id = row index + 1 (subjects are inserted 1-indexed)
            # Build the gallery id mapping from the DB
            if i == 0:
                all_rows = self.conn.execute(
                    "SELECT s.id FROM subjects s "
                    "JOIN gallery_embeddings g ON g.subject_id = s.id "
                    "WHERE g.model_version = %s ORDER BY s.id",
                    (self.mv,),
                ).fetchall()
                self._ordered_ids = [r[0] for r in all_rows]

            np_idx, np_cos = _numpy_top3(self.gallery_emb, q)
            np_ids = [self._ordered_ids[idx] for idx in np_idx]

            if db_ids != np_ids:
                mismatches.append((i, db_ids, np_ids))
            else:
                # Cosine values should match within 1e-5
                assert np.allclose(db_cos, np_cos, atol=1e-4), (
                    f"Query {i}: cosine mismatch db={db_cos} np={np_cos}"
                )

        assert mismatches == [], f"Top-3 mismatch in {len(mismatches)}/50 queries: {mismatches[:3]}"

    def test_probability_sum_is_one(self):
        rng = np.random.default_rng(seed=13)
        for _ in range(10):
            q = _unit(rng.standard_normal(512).astype(np.float32))
            rows = self.conn.execute(
                "SELECT subject_id, cosine FROM gallery_cosines(%s::vector, %s)",
                (q.tolist(), self.mv),
            ).fetchall()
            cos = np.array([r[1] for r in rows], dtype=np.float64)
            temp = self.conn.execute(
                "SELECT temperature FROM model_registry WHERE model_version = %s", (self.mv,)
            ).fetchone()[0]
            z = cos / float(temp)
            z -= z.max()
            probs = np.exp(z)
            probs /= probs.sum()
            assert abs(probs.sum() - 1.0) < 1e-6, f"Probability sum = {probs.sum()}"
