"""
D2.1 ingestion tests on the temporary test database.
- Idempotency: re-ingesting produces identical counts
- Partial CSV (header only) is handled without error
- NaN values in metrics are skipped (not stored as NULL)
"""

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

DB_DIR = Path(__file__).resolve().parents[1]
INGEST_DIR = DB_DIR / "ingest"
RUNS_ROOT = DB_DIR.parent / "model" / "runs"
REPORTS_ROOT = DB_DIR.parent / "model" / "reports"

sys.path.insert(0, str(INGEST_DIR))
sys.path.insert(0, str(DB_DIR / "scripts"))


MOCK_RUNS = ("20261101-0900_M2_mock_gan1", "20261101-0900_M3_mock_gan2")


def _ingest_once(conn, runs_root: Path = RUNS_ROOT):
    from ingest_runs import ingest_run, ingest_reports
    results = []
    for d in sorted(runs_root.iterdir()):
        if d.is_dir():
            results.append(ingest_run(conn, d, runs_root))
    n_reports = ingest_reports(conn, REPORTS_ROOT) if REPORTS_ROOT.exists() else 0
    return results, n_reports


def _mock_runs_root(tmp_path: Path) -> Path:
    """Copy the two mock telemetry runs into an isolated dir so the known totals hold
    regardless of which real runs are present in (or removed from) model/runs."""
    missing = [n for n in MOCK_RUNS if not (RUNS_ROOT / n).is_dir()]
    if missing:
        pytest.skip(f"mock telemetry fixtures removed (post-integration): {missing}")
    root = tmp_path / "mock_runs"
    root.mkdir()
    for name in MOCK_RUNS:
        shutil.copytree(RUNS_ROOT / name, root / name)
    return root


def _counts(conn):
    return {
        "runs": conn.execute("SELECT count(*) FROM train_runs").fetchone()[0],
        "metrics": conn.execute("SELECT count(*) FROM train_metrics").fetchone()[0],
        "steps": conn.execute("SELECT count(*) FROM train_steps").fetchone()[0],
        "artifacts": conn.execute("SELECT count(*) FROM run_artifacts").fetchone()[0],
        "reports": conn.execute("SELECT count(*) FROM eval_reports").fetchone()[0],
    }


class TestIngestionIdempotency:
    def test_reingestion_produces_identical_counts(self, db_conn, tmp_path):
        runs = _mock_runs_root(tmp_path)
        _ingest_once(db_conn, runs)
        c1 = _counts(db_conn)
        _ingest_once(db_conn, runs)
        c2 = _counts(db_conn)
        assert c1 == c2, f"Re-ingest changed counts: {c1} -> {c2}"

    def test_two_runs_expected_totals(self, db_conn, tmp_path):
        _ingest_once(db_conn, _mock_runs_root(tmp_path))
        c = _counts(db_conn)
        assert c["runs"] == 2
        assert c["metrics"] == 708, f"Expected 708 epoch values, got {c['metrics']}"
        assert c["steps"] == 4218, f"Expected 4218 step values, got {c['steps']}"
        assert c["artifacts"] == 64, f"Expected 64 artifacts, got {c['artifacts']}"
        assert c["reports"] >= 1


class TestPartialCSV:
    def test_header_only_epochs_csv_handled(self, db_conn, tmp_path):
        """A run with an epochs.csv that has only a header row should ingest without error."""
        from ingest_runs import ingest_run
        run_dir = tmp_path / "20261101-1200_M2_partial"
        (run_dir / "plots").mkdir(parents=True)
        (run_dir / "samples").mkdir()
        (run_dir / "eval").mkdir()
        (run_dir / "epochs.csv").write_text("epoch,val_rank1,val_rank3\n")
        (run_dir / "steps.csv").write_text("step,epoch,g_l1\n")
        (run_dir / "summary.json").write_text(json.dumps({"run_id": run_dir.name, "phase": "M2", "title": "partial"}))
        # Should not raise
        rid, ne, ns, na = ingest_run(db_conn, run_dir, tmp_path)
        assert ne == 0
        assert ns == 0


class TestNaNSkipping:
    def test_nan_values_not_stored(self, db_conn, tmp_path):
        """Rows with NaN metric values must be skipped (not inserted as NULL or causing errors)."""
        import csv
        from ingest_runs import ingest_run
        run_dir = tmp_path / "20261101-1300_M2_nantest"
        (run_dir / "plots").mkdir(parents=True)
        (run_dir / "samples").mkdir()
        (run_dir / "eval").mkdir()
        rows = [
            {"epoch": 5, "val_rank1": 0.5, "val_rank3": float("nan")},
            {"epoch": 10, "val_rank1": float("nan"), "val_rank3": 0.8},
            {"epoch": 15, "val_rank1": 0.6, "val_rank3": 0.85},
        ]
        with open(run_dir / "epochs.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["epoch", "val_rank1", "val_rank3"])
            w.writeheader()
            w.writerows(rows)
        (run_dir / "steps.csv").write_text("step,epoch,g_l1\n")
        (run_dir / "summary.json").write_text(json.dumps({"run_id": run_dir.name, "phase": "M2", "title": "nan test"}))
        ingest_run(db_conn, run_dir, tmp_path)

        # Only non-NaN values should be stored
        stored = db_conn.execute(
            "SELECT epoch, metric, value FROM train_metrics WHERE run_id = %s ORDER BY epoch, metric",
            (run_dir.name,),
        ).fetchall()
        for _, metric, value in stored:
            assert value is not None and not math.isnan(value), f"NaN stored for metric {metric}"
        # epoch 5: val_rank1 stored, val_rank3 skipped
        # epoch 10: val_rank1 skipped, val_rank3 stored
        # epoch 15: both stored
        assert len(stored) == 4, f"Expected 4 non-NaN rows, got {len(stored)}: {stored}"


class TestReportIngestion:
    def test_report_lands_in_eval_reports(self, db_conn):
        from ingest_runs import ingest_reports
        n = ingest_reports(db_conn, REPORTS_ROOT)
        assert n >= 1
        row = db_conn.execute(
            "SELECT name, payload FROM eval_reports WHERE name = 'val_final'"
        ).fetchone()
        assert row is not None
        payload = row[1] if isinstance(row[1], dict) else json.loads(row[1])
        assert "fused" in payload or "name" in payload
