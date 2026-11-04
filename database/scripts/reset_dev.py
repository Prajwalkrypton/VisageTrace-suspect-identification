"""
Reset the dev database from scratch: drop schema, migrate, seed mock gallery, create MOCK runs, ingest.
One command to get a full working dev database.

    python scripts/reset_dev.py

Reads DATABASE_URL from the environment or ../.env.
Target location: database/scripts/reset_dev.py
"""

import subprocess
import sys
from pathlib import Path

DB_DIR = Path(__file__).resolve().parents[1]
REPO = DB_DIR.parent
VENV_PY = DB_DIR / ".venv" / "bin" / "python"
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable


def run(args, **kw):
    print(f"+ {' '.join(str(a) for a in args)}")
    subprocess.run([str(a) for a in args], check=True, **kw)


def main():
    # 1. Reset schema and re-apply migrations
    run([PY, DB_DIR / "scripts" / "migrate.py", "--reset", "--yes"])
    run([PY, DB_DIR / "scripts" / "migrate.py"])

    # 2. Seed mock gallery
    run([PY, DB_DIR / "seed" / "seed_mock.py"])

    # 3. Create MOCK training runs
    runs_dir = REPO / "model" / "runs"
    m2_dir = runs_dir / "20261101-0900_M2_mock_gan1"
    m3_dir = runs_dir / "20261101-0900_M3_mock_gan2"
    if not m2_dir.exists():
        run([PY, DB_DIR / "ingest" / "make_mock_run.py",
             "--out", str(runs_dir), "--phase", "M2", "--name", "mock_gan1", "--epochs", "120"])
    if not m3_dir.exists():
        run([PY, DB_DIR / "ingest" / "make_mock_run.py",
             "--out", str(runs_dir), "--phase", "M3", "--name", "mock_gan2", "--epochs", "60", "--mask"])

    # 4. Write mock eval report
    import json
    report_dir = REPO / "model" / "reports" / "mock_val_final"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_file = report_dir / "summary.json"
    if not report_file.exists():
        report_file.write_text(json.dumps({
            "name": "val_final", "note": "MOCK NUMBERS, structure only",
            "fused": {"rank1": 0.0, "rank3": 0.0, "auc": 0.0, "f1": 0.0},
        }, indent=2))

    # 5. Ingest runs and reports
    run([PY, DB_DIR / "ingest" / "ingest_runs.py",
         "--runs", str(runs_dir), "--reports", str(REPO / "model" / "reports")])

    print("\nPASS: dev database reset complete")


if __name__ == "__main__":
    main()
