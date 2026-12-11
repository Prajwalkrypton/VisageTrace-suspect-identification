"""
Ingest model training runs and evaluation reports into the telemetry tables, so the dashboard reads them from Postgres.
Idempotent per run (a run is deleted and re-inserted). Safe to run while training: partial CSVs are fine.

    python ingest/ingest_runs.py --runs ../model/runs --reports ../model/reports
    python ingest/ingest_runs.py --runs ../model/runs --only 20261102-0930_M2_finetune
    python ingest/ingest_runs.py --runs ../model/runs --watch 60          # re-ingest every 60 s during training

Run folder format: docs/model/shared/training_protocol.md section 4. Report format: metrics_and_plots.md.
Target location: database/ingest/ingest_runs.py
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from migrate import database_url  # noqa: E402

def _read_csv(path: Path):
    """Read a telemetry CSV, tolerating a file that is empty or has no header (blank smoke runs)."""
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


STEP_EVERY = 10          # keep every 10th logged step row (steps are already logged every 10 iterations)
PHASE_TITLES = {"M2": "GAN 1.0", "M3": "GAN 2.0", "M4": "Fusion", "M5": "Buffer", "T0": "Final test"}


def _num(v):
    try:
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def _long(df, xcol):
    df = df.copy()
    rows = []
    for _, r in df.iterrows():
        x = int(r[xcol])
        for c in df.columns:
            if c == xcol:
                continue
            v = _num(r[c])
            if v is not None:
                rows.append((x, c, v))
    return rows


def ingest_run(conn, run_dir: Path, runs_root: Path):
    run_id = run_dir.name
    parts = run_id.split("_")
    phase = parts[1] if len(parts) > 2 else "other"
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    config = {}
    if (run_dir / "config.yaml").exists():
        import yaml
        config = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    title = summary.get("title") or f"{PHASE_TITLES.get(phase, phase)} {'_'.join(parts[2:])}".strip()
    with conn.transaction():
        conn.execute("DELETE FROM train_runs WHERE run_id = %s", (run_id,))
        conn.execute("""INSERT INTO train_runs (run_id, phase, title, started_at, config, summary)
                        VALUES (%s, %s, %s, to_timestamp(%s, 'YYYYMMDD-HH24MI'), %s, %s)""",
                     (run_id, phase, title, parts[0], json.dumps(config, default=str), json.dumps(summary, default=str)))
        n_ep = n_st = 0
        ep = _read_csv(run_dir / "epochs.csv") if (run_dir / "epochs.csv").exists() else None
        if ep is not None and not ep.empty:
            rows = _long(ep, "epoch")
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO train_metrics (run_id, epoch, metric, value) VALUES (%s, %s, %s, %s) "
                                "ON CONFLICT DO NOTHING", [(run_id, *r) for r in rows])
            n_ep = len(rows)
        st = _read_csv(run_dir / "steps.csv") if (run_dir / "steps.csv").exists() else None
        if st is not None and not st.empty:
            st = st.iloc[::max(1, STEP_EVERY // 10)] if len(st) > 20000 else st
            rows = _long(st, "step")
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO train_steps (run_id, step, metric, value) VALUES (%s, %s, %s, %s) "
                                "ON CONFLICT DO NOTHING", [(run_id, *r) for r in rows])
            n_st = len(rows)
        arts = []
        for kind, pattern in (("plot", "plots/*.png"), ("gif", "plots/*.gif"), ("sample", "samples/*.png"),
                              ("json", "summary.json"), ("report", "anomalies.md")):
            for p in sorted(run_dir.glob(pattern)):
                arts.append((run_id, kind, p.name if kind != "sample" else f"samples/{p.name}",
                             p.relative_to(runs_root).as_posix()))
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO run_artifacts (run_id, kind, name, path) VALUES (%s, %s, %s, %s) "
                            "ON CONFLICT DO NOTHING", arts)
    return run_id, n_ep, n_st, len(arts)


def ingest_reports(conn, reports_root: Path):
    n = 0
    for p in sorted(reports_root.glob("*/summary.json")):
        payload = json.loads(p.read_text())
        name = payload.get("name") or p.parent.name
        conn.execute("""INSERT INTO eval_reports (name, payload) VALUES (%s, %s)
                        ON CONFLICT (name) DO UPDATE SET payload = EXCLUDED.payload, created_at = now()""",
                     (name, json.dumps(payload)))
        n += 1
    return n


def run_once(a):
    runs_root = Path(a.runs).resolve()
    with psycopg.connect(database_url(), autocommit=True) as conn:
        dirs = [d for d in sorted(runs_root.iterdir()) if d.is_dir() and (not a.only or d.name == a.only)]
        for d in dirs:
            rid, ne, ns, na = ingest_run(conn, d, runs_root)
            print(f"run {rid}: {ne} epoch values, {ns} step values, {na} artifacts")
        if a.reports and Path(a.reports).exists():
            print(f"reports: {ingest_reports(conn, Path(a.reports))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--reports", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--watch", type=int, default=0)
    a = ap.parse_args()
    while True:
        run_once(a)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
