from typing import Dict, Any, Optional


def get_active_model(conn) -> Dict[str, Any]:
    row = conn.execute(
        "SELECT model_version, mode, recognizer, temperature, threshold, is_active FROM model_registry WHERE is_active LIMIT 1"
    ).fetchone()
    if not row:
        return {
            "model_version": "mock-0.1",
            "mode": "mock",
            "recognizer": "arcface_w600k_r50",
            "temperature": 0.05,
            "threshold": 0.30,
            "is_active": True,
        }
    return {
        "model_version": row[0],
        "mode": row[1],
        "recognizer": row[2],
        "temperature": float(row[3]),
        "threshold": float(row[4]),
        "is_active": bool(row[5]),
    }


def get_gallery_stats(conn, model_version: Optional[str] = None) -> int:
    try:
        if model_version:
            row = conn.execute(
                "SELECT count(id) FROM gallery_embeddings WHERE model_version = %s",
                (model_version,),
            ).fetchone()
        else:
            row = conn.execute(
                """SELECT embeddings FROM v_gallery_stats WHERE is_active LIMIT 1"""
            ).fetchone()
        return int(row[0]) if row and row[0] is not None else 0
    except Exception:
        return 0

