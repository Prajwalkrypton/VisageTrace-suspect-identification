import json
from typing import Dict, Any, List, Optional, Tuple
from uuid import UUID
import numpy as np


def insert_query(
    conn,
    query_id: UUID,
    model_version: str,
    fusion_method: str,
    alpha: Optional[float],
    has_sketch: bool,
    has_cctv: bool,
    e_sketch: Optional[np.ndarray],
    e_cctv: Optional[np.ndarray],
    e_fused: Optional[np.ndarray],
    stage_paths: Dict[str, str],
    branch_info: Dict[str, Any],
    timings_ms: Dict[str, float],
    created_at=None,
):
    conn.execute(
        """INSERT INTO queries (
            id, created_at, model_version, fusion_method, alpha, has_sketch, has_cctv,
            e_sketch, e_cctv, e_fused, stage_paths, branch_info, timings_ms
        ) VALUES (
            %s, coalesce(%s, now()), %s, %s, %s, %s, %s,
            %s::vector, %s::vector, %s::vector, %s::jsonb, %s::jsonb, %s::jsonb
        )""",
        (
            query_id,
            created_at,
            model_version,
            fusion_method,
            alpha,
            has_sketch,
            has_cctv,
            e_sketch,
            e_cctv,
            e_fused,
            json.dumps(stage_paths),
            json.dumps(branch_info),
            json.dumps(timings_ms),
        ),
    )


def insert_query_results(
    conn,
    query_id: UUID,
    round_num: int,
    matches: List[Dict[str, Any]],
):
    for rank, m in enumerate(matches, start=1):
        conn.execute(
            """INSERT INTO query_results (
                query_id, round, rank, subject_id, cosine, probability, above_threshold, region_scores
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s::jsonb
            )""",
            (
                query_id,
                round_num,
                rank,
                m["subject_id"],
                m["cosine"],
                m["probability"],
                m["above_threshold"],
                json.dumps(m.get("region_scores", {})),
            ),
        )


def list_query_history(
    conn,
    limit: int = 20,
    offset: int = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    count_row = conn.execute("SELECT count(*) FROM queries").fetchone()
    total = count_row[0] if count_row else 0

    sql = """
        SELECT
            h.id, h.created_at, h.model_version, h.fusion_method, h.has_sketch, h.has_cctv,
            h.top1_subject_id, h.top1_subject_code, h.top1_display_name,
            h.top1_cosine, h.top1_probability, h.top1_above_threshold,
            h.feedback_count, q.stage_paths, s.split, s.attributes
        FROM v_query_history h
        JOIN queries q ON q.id = h.id
        LEFT JOIN subjects s ON s.id = h.top1_subject_id
        ORDER BY h.created_at DESC
        LIMIT %s OFFSET %s
    """
    rows = conn.execute(sql, (limit, offset)).fetchall()

    items = []
    for r in rows:
        qid = r[0]
        c_at = r[1]
        fusion_m = r[3]
        has_sk = r[4]
        has_cc = r[5]

        top1 = None
        if r[6] is not None:
            top1 = {
                "rank": 1,
                "subject": {
                    "id": r[6],
                    "subject_code": r[7],
                    "display_name": r[8],
                    "split": r[14],
                    "photo_url": f"/media/gallery/{r[7]}",
                    "attributes": r[15] if isinstance(r[15], dict) else json.loads(r[15] or "{}"),
                },
                "cosine": float(r[9]),
                "probability": float(r[10]),
                "above_threshold": bool(r[11]),
                "region_scores": {},
            }

        fb_cnt = int(r[12])
        stages = r[13] if isinstance(r[13], dict) else json.loads(r[13] or "{}")
        thumb = stages.get("cctv_input") or stages.get("sketch_input")

        items.append({
            "query_id": qid,
            "created_at": c_at,
            "fusion_method": fusion_m,
            "has_sketch": has_sk,
            "has_cctv": has_cc,
            "top1": top1,
            "feedback_count": fb_cnt,
            "thumbnail_url": thumb,
        })

    return items, total


def get_query(conn, query_id: UUID) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        """SELECT
            id, created_at, model_version, fusion_method, alpha, has_sketch, has_cctv,
            stage_paths, branch_info, timings_ms, e_sketch, e_cctv, e_fused
           FROM queries WHERE id = %s""",
        (query_id,),
    ).fetchone()

    if not row:
        return None

    stages_dict = row[7] if isinstance(row[7], dict) else json.loads(row[7] or "{}")
    branch_dict = row[8] if isinstance(row[8], dict) else json.loads(row[8] or "{}")
    timings_dict = row[9] if isinstance(row[9], dict) else json.loads(row[9] or "{}")

    # get latest round
    max_round_row = conn.execute(
        "SELECT coalesce(max(round), 0) FROM query_results WHERE query_id = %s",
        (query_id,),
    ).fetchone()
    latest_round = max_round_row[0] if max_round_row else 0

    res_rows = conn.execute(
        """SELECT r.rank, r.subject_id, s.subject_code, s.display_name, s.split, s.photo_path,
                  r.cosine, r.probability, r.above_threshold, r.region_scores, s.attributes
           FROM query_results r
           JOIN subjects s ON s.id = r.subject_id
           WHERE r.query_id = %s AND r.round = %s
           ORDER BY r.rank ASC""",
        (query_id, latest_round),
    ).fetchall()

    results = []
    for rr in res_rows:
        attrs = rr[10] if isinstance(rr[10], dict) else json.loads(rr[10] or "{}")
        r_scores = rr[9] if isinstance(rr[9], dict) else json.loads(rr[9] or "{}")
        results.append({
            "rank": rr[0],
            "subject": {
                "id": rr[1],
                "subject_code": rr[2],
                "display_name": rr[3],
                "split": rr[4],
                "photo_url": f"/media/gallery/{rr[2]}",
                "attributes": attrs,
            },
            "cosine": float(rr[6]),
            "probability": float(rr[7]),
            "above_threshold": bool(rr[8]),
            "region_scores": r_scores,
        })

    return {
        "query_id": row[0],
        "created_at": row[1],
        "model_version": row[2],
        "fusion_method": row[3],
        "alpha": row[4],
        "has_sketch": row[5],
        "has_cctv": row[6],
        "stage_paths": stages_dict,
        "branch_info": branch_dict,
        "timings_ms": timings_dict,
        "e_sketch": row[10],
        "e_cctv": row[11],
        "e_fused": row[12],
        "round": latest_round,
        "results": results,
    }


def insert_feedback(conn, query_id: UUID, subject_id: int, label: int):
    conn.execute(
        """INSERT INTO feedback (query_id, subject_id, label)
           VALUES (%s, %s, %s)""",
        (query_id, subject_id, label),
    )


def get_feedback_labels(conn, query_id: UUID) -> Dict[int, int]:
    rows = conn.execute(
        """SELECT subject_id, label FROM feedback
           WHERE query_id = %s
           ORDER BY id ASC""",
        (query_id,),
    ).fetchall()
    labels = {}
    for sid, lbl in rows:
        labels[sid] = lbl
    return labels


def get_latest_round(conn, query_id: UUID) -> int:
    row = conn.execute(
        "SELECT coalesce(max(round), 0) FROM query_results WHERE query_id = %s",
        (query_id,),
    ).fetchone()
    return int(row[0]) if row else 0

