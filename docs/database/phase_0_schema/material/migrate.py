"""
Apply SQL migrations in order. Idempotent: each file runs once, recorded in schema_migrations.

    python scripts/migrate.py                 # apply pending
    python scripts/migrate.py --status        # list applied / pending
    python scripts/migrate.py --reset --yes   # DROP schema public and re-apply everything (dev only)

Reads DATABASE_URL from the environment or ../.env. Target location: database/scripts/migrate.py
"""

import argparse
import os
import sys
from pathlib import Path

import psycopg

DB_DIR = Path(__file__).resolve().parents[1]
MIGRATIONS = DB_DIR / "migrations"


def database_url():
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    env = DB_DIR.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("DATABASE_URL="):
                return line.split("=", 1)[1].split("#")[0].strip()
    sys.exit("DATABASE_URL not set (env var or ../.env)")


def applied(conn):
    exists = conn.execute("SELECT to_regclass('public.schema_migrations') IS NOT NULL").fetchone()[0]
    if not exists:
        return set()
    return {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    files = sorted(MIGRATIONS.glob("*.sql"))
    with psycopg.connect(database_url(), autocommit=True) as conn:
        if a.reset:
            if not a.yes:
                sys.exit("--reset drops every table; add --yes to confirm")
            conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
            print("schema reset")
        done = applied(conn)
        pending = [f for f in files if f.stem not in done]
        if a.status:
            for f in files:
                print(f"{'applied ' if f.stem in done else 'PENDING '} {f.name}")
            return 0
        for f in pending:
            with conn.transaction():
                conn.execute(f.read_text())
                conn.execute("INSERT INTO schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING", (f.stem,))
            print(f"applied {f.name}")
        if not pending:
            print("up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
