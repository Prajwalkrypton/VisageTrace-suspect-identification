"""
Dump the database to database/backups/<timestamp>.dump using pg_dump inside the container.

    python scripts/backup.py

Reads DATABASE_URL from the environment or ../.env.
The backups/ folder is gitignored. Keep at most the last 5 dumps to save disk.
Target location: database/scripts/backup.py
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from migrate import database_url  # noqa: E402

BACKUPS = Path(__file__).resolve().parents[1] / "backups"
MAX_KEEP = 5


def main():
    url = database_url()
    parsed = urlparse(url)

    BACKUPS.mkdir(exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_file = BACKUPS / f"{ts}.dump"

    cmd = [
        "docker", "exec", "visagetrace-db",
        "pg_dump",
        f"--username={parsed.username}",
        f"--dbname={parsed.path.lstrip('/')}",
        "--format=custom",
    ]
    print(f"+ {' '.join(cmd)} > {out_file}")
    with open(out_file, "wb") as fh:
        result = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE)

    if result.returncode != 0:
        out_file.unlink(missing_ok=True)
        sys.exit(f"FAIL: pg_dump exited {result.returncode}: {result.stderr.decode()}")

    size_kb = out_file.stat().st_size // 1024
    print(f"PASS: backup written to {out_file} ({size_kb} KB)")

    # Prune old backups
    dumps = sorted(BACKUPS.glob("*.dump"))
    for old in dumps[:-MAX_KEEP]:
        old.unlink()
        print(f"pruned {old.name}")


if __name__ == "__main__":
    main()
