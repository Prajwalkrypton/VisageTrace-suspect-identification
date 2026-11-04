"""
Test fixtures: create a fresh temporary database per test session, apply migrations, yield a
psycopg connection with pgvector registered, then drop the database on teardown.
"""

import os
import random
import string
import sys
from pathlib import Path

import psycopg
import pytest
from pgvector.psycopg import register_vector

DB_DIR = Path(__file__).resolve().parents[1]
MIGRATIONS = DB_DIR / "migrations"


def _admin_url() -> str:
    base = os.environ.get("DATABASE_URL")
    if not base:
        env = DB_DIR.parent / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.strip().startswith("DATABASE_URL="):
                    base = line.split("=", 1)[1].split("#")[0].strip()
    if not base:
        sys.exit("DATABASE_URL not set")
    return base


def _make_test_db_name() -> str:
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    return f"visagetrace_test_{suffix}"


@pytest.fixture(scope="session")
def db_url():
    """URL of the temporary test database (created once per session)."""
    admin_url = _admin_url()
    test_db = _make_test_db_name()

    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{test_db}"')

    parts = admin_url.rsplit("/", 1)
    test_url = f"{parts[0]}/{test_db}"

    with psycopg.connect(test_url, autocommit=True) as conn:
        files = sorted(MIGRATIONS.glob("*.sql"))
        for f in files:
            with conn.transaction():
                conn.execute(f.read_text())

    yield test_url

    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s",
            (test_db,),
        )
        admin.execute(f'DROP DATABASE IF EXISTS "{test_db}"')


@pytest.fixture(scope="session")
def db_conn(db_url):
    with psycopg.connect(db_url, autocommit=True) as conn:
        register_vector(conn)
        yield conn
