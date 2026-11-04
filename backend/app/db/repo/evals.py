import json
from typing import Optional
from app.schemas.contract import EvalReport


def get_eval_report(conn, name: str) -> Optional[EvalReport]:
    row = conn.execute(
        """SELECT name, created_at, payload
           FROM eval_reports
           WHERE name = %s""",
        (name,),
    ).fetchone()

    if not row:
        return None

    payload = row[2] if isinstance(row[2], dict) else json.loads(row[2] or "{}")
    return EvalReport(
        name=row[0],
        created_at=row[1],
        payload=payload,
    )

