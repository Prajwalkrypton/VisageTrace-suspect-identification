import json
from typing import Dict, Any, List, Optional, Tuple


def list_subjects(
    conn,
    split: Optional[str] = None,
    q: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    conditions = []
    params = []

    if split:
        conditions.append("split = %s")
        params.append(split)

    if q:
        conditions.append("(subject_code ILIKE %s OR display_name ILIKE %s)")
        q_pattern = f"%{q}%"
        params.extend([q_pattern, q_pattern])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    count_sql = f"SELECT count(*) FROM subjects {where_clause}"
    total = conn.execute(count_sql, tuple(params)).fetchone()[0]

    select_sql = f"""
        SELECT id, subject_code, display_name, split, photo_path, attributes
        FROM subjects
        {where_clause}
        ORDER BY id ASC
        LIMIT %s OFFSET %s
    """
    rows = conn.execute(select_sql, tuple(params + [limit, offset])).fetchall()

    items = []
    for r in rows:
        attrs = r[5]
        if isinstance(attrs, str):
            try:
                attrs = json.loads(attrs)
            except Exception:
                attrs = {}
        items.append({
            "id": r[0],
            "subject_code": r[1],
            "display_name": r[2],
            "split": r[3],
            "photo_url": f"/media/gallery/{r[1]}",
            "attributes": attrs or {},
        })

    return items, total


def get_subject(conn, subject_id: int) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        """SELECT id, subject_code, display_name, split, photo_path, attributes
           FROM subjects WHERE id = %s""",
        (subject_id,),
    ).fetchone()
    if not row:
        return None
    attrs = row[5]
    if isinstance(attrs, str):
        try:
            attrs = json.loads(attrs)
        except Exception:
            attrs = {}
    return {
        "id": row[0],
        "subject_code": row[1],
        "display_name": row[2],
        "split": row[3],
        "photo_url": f"/media/gallery/{row[1]}",
        "photo_path": row[4],
        "attributes": attrs or {},
    }


def get_subject_by_code(conn, subject_code: str) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        """SELECT id, subject_code, display_name, split, photo_path, attributes
           FROM subjects WHERE subject_code = %s""",
        (subject_code,),
    ).fetchone()
    if not row:
        return None
    attrs = row[5]
    if isinstance(attrs, str):
        try:
            attrs = json.loads(attrs)
        except Exception:
            attrs = {}
    return {
        "id": row[0],
        "subject_code": row[1],
        "display_name": row[2],
        "split": row[3],
        "photo_url": f"/media/gallery/{row[1]}",
        "photo_path": row[4],
        "attributes": attrs or {},
    }


def create_subject(
    conn,
    subject_code: str,
    display_name: str,
    split: str,
    photo_path: str,
    attributes: Dict[str, Any],
) -> int:
    row = conn.execute(
        """INSERT INTO subjects (subject_code, display_name, split, photo_path, attributes)
           VALUES (%s, %s, %s, %s, %s::jsonb)
           RETURNING id""",
        (subject_code, display_name, split, photo_path, json.dumps(attributes)),
    ).fetchone()
    return row[0]


def insert_gallery_embedding(
    conn,
    subject_id: int,
    model_version: str,
    emb,
    quality: float = 1.0,
):
    conn.execute(
        """INSERT INTO gallery_embeddings (subject_id, model_version, emb, quality)
           VALUES (%s, %s, %s::vector, %s)
           ON CONFLICT (subject_id, model_version) DO UPDATE
           SET emb = EXCLUDED.emb, quality = EXCLUDED.quality""",
        (subject_id, model_version, emb, quality),
    )

