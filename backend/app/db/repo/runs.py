import json
from typing import Dict, Any, List, Optional
from app.schemas.contract import RunSummary, RunDetail, RunSeries, SeriesPoint, Artifact


def list_runs(conn) -> List[RunSummary]:
    rows = conn.execute(
        """SELECT run_id, phase, title, started_at, summary
           FROM train_runs
           ORDER BY started_at DESC NULLS LAST, run_id DESC"""
    ).fetchall()

    items = []
    for r in rows:
        summary = r[4] if isinstance(r[4], dict) else json.loads(r[4] or "{}")
        best_epoch = summary.get("best_epoch")
        best = summary.get("best", {})
        items.append(
            RunSummary(
                run_id=r[0],
                phase=r[1],
                title=r[2],
                started_at=r[3],
                best_epoch=best_epoch,
                best=best,
            )
        )
    return items


def get_run(conn, run_id: str) -> Optional[RunDetail]:
    row = conn.execute(
        """SELECT run_id, phase, title, started_at, summary, config
           FROM train_runs WHERE run_id = %s""",
        (run_id,),
    ).fetchone()
    if not row:
        return None

    summary = row[4] if isinstance(row[4], dict) else json.loads(row[4] or "{}")
    config = row[5] if isinstance(row[5], dict) else json.loads(row[5] or "{}")
    best_epoch = summary.get("best_epoch")
    best = summary.get("best", {})

    return RunDetail(
        run_id=row[0],
        phase=row[1],
        title=row[2],
        started_at=row[3],
        best_epoch=best_epoch,
        best=best,
        config=config,
        summary=summary,
    )


def run_exists(conn, run_id: str) -> bool:
    return conn.execute("SELECT 1 FROM train_runs WHERE run_id = %s", (run_id,)).fetchone() is not None


def get_run_series(
    conn,
    run_id: str,
    level: str = "epoch",
    metrics: Optional[List[str]] = None,
) -> RunSeries:
    table = "train_steps" if level == "step" else "train_metrics"
    x_col = "step" if level == "step" else "epoch"

    conditions = ["run_id = %s"]
    params = [run_id]

    if metrics:
        conditions.append("metric = ANY(%s)")
        params.append(metrics)

    sql = f"""
        SELECT {x_col}, metric, value
        FROM {table}
        WHERE {' AND '.join(conditions)}
        ORDER BY {x_col} ASC
    """
    rows = conn.execute(sql, tuple(params)).fetchall()

    series_dict: Dict[str, List[SeriesPoint]] = {}
    for x_val, met, val in rows:
        if met not in series_dict:
            series_dict[met] = []
        series_dict[met].append(SeriesPoint(x=float(x_val), y=val if val is not None else None))

    # Thin step series to <= 2000 points per metric
    if level == "step":
        for met in series_dict:
            pts = series_dict[met]
            if len(pts) > 2000:
                step_size = len(pts) / 2000
                series_dict[met] = [pts[int(i * step_size)] for i in range(2000)]

    return RunSeries(run_id=run_id, level=level, series=series_dict)


def get_run_artifacts(conn, run_id: str) -> List[Artifact]:
    rows = conn.execute(
        """SELECT kind, name, path FROM run_artifacts
           WHERE run_id = %s
           ORDER BY name ASC""",
        (run_id,),
    ).fetchall()

    artifacts = []
    for kind, name, path in rows:
        artifacts.append(
            Artifact(
                kind=kind,
                name=name,
                url=f"/media/runs/{path}",
            )
        )
    return artifacts

