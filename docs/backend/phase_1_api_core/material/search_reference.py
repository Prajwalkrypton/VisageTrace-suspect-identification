"""
Reference search logic for the backend (tested against Postgres 16 + pgvector with the contract schema).

Target location in repo: backend/app/services/search_service.py (+ feedback_service.py for rocchio_rerank)
Connections must have pgvector registered: `from pgvector.psycopg import register_vector; register_vector(conn)`.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class Hit:
    subject_id: int
    subject_code: str
    display_name: str
    split: str
    photo_path: str
    cosine: float
    probability: float
    above_threshold: bool


def as_numpy(v):
    """pgvector-python returns numpy arrays in older versions and a Vector object in newer ones."""
    if hasattr(v, "to_numpy"):
        v = v.to_numpy()
    return np.asarray(v, dtype=np.float32)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def _softmax_probs(cos_by_id: dict, temperature: float, exclude: Sequence[int] = ()):
    ids = [i for i in cos_by_id if i not in set(exclude)]
    z = np.array([cos_by_id[i] for i in ids], dtype=np.float64) / temperature
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    return dict(zip(ids, p.tolist()))


def active_model(conn):
    row = conn.execute("SELECT model_version, temperature, threshold FROM model_registry WHERE is_active").fetchone()
    if row is None:
        raise RuntimeError("no active model in model_registry")
    return {"model_version": row[0], "temperature": float(row[1]), "threshold": float(row[2])}


def _rows_to_hits(rows, probs, threshold):
    return [Hit(r[0], r[1], r[2], r[3], r[4], float(r[5]), float(probs.get(r[0], 0.0)), float(r[5]) >= threshold)
            for r in rows]


def topk(conn, q, k=3, splits: Optional[List[str]] = None, exclude: Sequence[int] = ()):
    """Top-k for one fused vector, with softmax probabilities over the whole search scope."""
    m = active_model(conn)
    q = _unit(q)
    rows = conn.execute("SELECT * FROM search_gallery(%s::vector, %s::int, NULL, %s::text[])",
                        (q, k + len(exclude), splits)).fetchall()
    rows = [r for r in rows if r[0] not in set(exclude)][:k]
    cos = dict(conn.execute("SELECT * FROM gallery_cosines(%s::vector, NULL, %s::text[])", (q, splits)).fetchall())
    return _rows_to_hits(rows, _softmax_probs(cos, m["temperature"], exclude), m["threshold"]), m


def topk_score_level(conn, e_s, e_c, w_sketch=0.5, k=3, splits=None, exclude: Sequence[int] = ()):
    """Score-level fusion (method 'score'): weighted sum of the two cosines."""
    m = active_model(conn)
    e_s, e_c = _unit(e_s), _unit(e_c)
    rows = conn.execute("SELECT * FROM search_gallery_score(%s::vector, %s::vector, %s::float8, %s::int, NULL, %s::text[])",
                        (e_s, e_c, w_sketch, k + len(exclude), splits)).fetchall()
    rows = [r for r in rows if r[0] not in set(exclude)][:k]
    cs = dict(conn.execute("SELECT * FROM gallery_cosines(%s::vector, NULL, %s::text[])", (e_s, splits)).fetchall())
    cc = dict(conn.execute("SELECT * FROM gallery_cosines(%s::vector, NULL, %s::text[])", (e_c, splits)).fetchall())
    fused = {i: w_sketch * cs[i] + (1 - w_sketch) * cc[i] for i in cs}
    return _rows_to_hits(rows, _softmax_probs(fused, m["temperature"], exclude), m["threshold"]), m


def gallery_vectors(conn, subject_ids: Sequence[int]):
    if not subject_ids:
        return []
    rows = conn.execute("""SELECT g.emb FROM gallery_embeddings g
                           WHERE g.model_version = active_model_version() AND g.subject_id = ANY(%s)""",
                        (list(subject_ids),)).fetchall()
    return [as_numpy(r[0]) for r in rows]


def rocchio_rerank(conn, base_q, labels: dict, k=3, splits=None, beta=0.5, gamma=0.25):
    """labels: {subject_id: -1 | 0 | 1}. Rejected (-1) subjects are excluded from the new results."""
    rel = [s for s, l in labels.items() if l == 1]
    rej = [s for s, l in labels.items() if l == -1]
    q = _unit(base_q).astype(np.float64)
    rv, jv = gallery_vectors(conn, rel), gallery_vectors(conn, rej)
    if rv:
        q = q + beta * np.mean(rv, axis=0)
    if jv:
        q = q - gamma * np.mean(jv, axis=0)
    return topk(conn, _unit(q), k=k, splits=splits, exclude=rej)
