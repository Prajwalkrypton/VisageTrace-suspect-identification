from typing import Optional, Sequence
import numpy as np
from app.services.search_service import as_numpy, _unit, topk


def gallery_vectors(conn, subject_ids: Sequence[int]):
    if not subject_ids:
        return []
    rows = conn.execute(
        """SELECT g.emb FROM gallery_embeddings g
           WHERE g.model_version = active_model_version() AND g.subject_id = ANY(%s)""",
        (list(subject_ids),),
    ).fetchall()
    return [as_numpy(r[0]) for r in rows]


def rocchio_rerank(
    conn,
    base_q,
    labels: dict,
    k: int = 3,
    splits: Optional[list] = None,
    beta: float = 0.5,
    gamma: float = 0.25,
):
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

