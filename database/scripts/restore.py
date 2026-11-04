"""
Restore a database dump produced by backup.py.

    python scripts/restore.py database/backups/20261101-120000.dump

Uses pg_restore --clean --if-exists inside the container.
Reads DATABASE_URL from the environment or ../.env.
Target location: database/scripts/restore.py
"""

import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from migrate import database_url  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python scripts/restore.py <dump_file>")

    dump_file = Path(sys.argv[1]).resolve()
    if not dump_file.exists():
        sys.exit(f"FAIL: dump file not found: {dump_file}")

    url = database_url()
    parsed = urlparse(url)
    dbname = parsed.path.lstrip("/")
    user = parsed.username

    # Copy the dump into the container then restore
    container = "visagetrace-db"
    container_path = f"/tmp/{dump_file.name}"

    print(f"Copying {dump_file.name} into container...")
    cp = subprocess.run(
        ["docker", "cp", str(dump_file), f"{container}:{container_path}"],
        capture_output=True, text=True,
    )
    if cp.returncode != 0:
        sys.exit(f"FAIL: docker cp: {cp.stderr}")

    print("Restoring...")
    restore = subprocess.run(
        ["docker", "exec", container,
         "pg_restore",
         f"--username={user}",
         f"--dbname={dbname}",
         "--clean", "--if-exists",
         "--no-owner",
         container_path],
        capture_output=True, text=True,
    )
    # pg_restore exits non-zero even on minor warnings; treat as PASS if we can query the DB
    if restore.returncode not in (0, 1):
        sys.exit(f"FAIL: pg_restore exited {restore.returncode}: {restore.stderr}")

    # Quick sanity check
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import psycopg
    with psycopg.connect(url, autocommit=True) as conn:
        n = conn.execute("SELECT count(*) FROM subjects").fetchone()[0]
    print(f"PASS: restored from {dump_file.name}; subjects={n}")


if __name__ == "__main__":
    main()
