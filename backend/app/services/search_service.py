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
    if hasattr(v, "to_numpy"):
        v = v.to_numpy()
    return np.asarray(v, dtype=np.float32)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return v
    return v / norm


def _softmax_probs(cos_by_id: dict, temperature: float, exclude: Sequence[int] = ()):
    ids = [i for i in cos_by_id if i not in set(exclude)]
    if not ids:
        return {}
    z = np.array([cos_by_id[i] for i in ids], dtype=np.float64) / max(temperature, 1e-6)
    z -= z.max()
    p = np.exp(z)
    s = p.sum()
    if s > 0:
        p /= s
    return dict(zip(ids, p.tolist()))


def active_model(conn):
    row = conn.execute("SELECT model_version, temperature, threshold FROM model_registry WHERE is_active").fetchone()
    if row is None:
        return {"model_version": "mock-0.1", "temperature": 0.05, "threshold": 0.30}
    return {"model_version": row[0], "temperature": float(row[1]), "threshold": float(row[2])}


def _rows_to_hits(rows, probs, threshold):
    return [
        Hit(
            subject_id=r[0],
            subject_code=r[1],
            display_name=r[2],
            split=r[3],
            photo_path=r[4],
            cosine=float(r[5]),
            probability=float(probs.get(r[0], 0.0)),
            above_threshold=float(r[5]) >= threshold,
        )
        for r in rows
    ]


def topk(conn, q, k: int = 3, splits: Optional[List[str]] = None, exclude: Sequence[int] = ()):
    m = active_model(conn)
    q = _unit(q)
    rows = conn.execute(
        "SELECT * FROM search_gallery(%s::vector, %s::int, NULL, %s::text[])",
        (q, k + len(exclude), splits),
    ).fetchall()
    rows = [r for r in rows if r[0] not in set(exclude)][:k]
    cos = dict(conn.execute("SELECT * FROM gallery_cosines(%s::vector, NULL, %s::text[])", (q, splits)).fetchall())
    return _rows_to_hits(rows, _softmax_probs(cos, m["temperature"], exclude), m["threshold"]), m


def topk_score_level(conn, e_s, e_c, w_sketch: float = 0.5, k: int = 3, splits: Optional[List[str]] = None, exclude: Sequence[int] = ()):
    m = active_model(conn)
    e_s, e_c = _unit(e_s), _unit(e_c)
    rows = conn.execute(
        "SELECT * FROM search_gallery_score(%s::vector, %s::vector, %s::float8, %s::int, NULL, %s::text[])",
        (e_s, e_c, w_sketch, k + len(exclude), splits),
    ).fetchall()
    rows = [r for r in rows if r[0] not in set(exclude)][:k]
    cs = dict(conn.execute("SELECT * FROM gallery_cosines(%s::vector, NULL, %s::text[])", (e_s, splits)).fetchall())
    cc = dict(conn.execute("SELECT * FROM gallery_cosines(%s::vector, NULL, %s::text[])", (e_c, splits)).fetchall())
    fused = {i: w_sketch * cs[i] + (1 - w_sketch) * cc[i] for i in cs}
    return _rows_to_hits(rows, _softmax_probs(fused, m["temperature"], exclude), m["threshold"]), m

