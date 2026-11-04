"""
D1.2 seed tests: idempotent re-seed, activation swap, purge_model.py.
All run against the temporary test database from conftest.py.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest
from pgvector.psycopg import register_vector

DB_DIR = Path(__file__).resolve().parents[1]
SEED_DIR = DB_DIR / "seed"
MOCK_EXPORT = SEED_DIR / "mock_export"


def _load_export_and_seed(conn, export_dir):
    """Helper: run seed_from_export logic directly against the given connection."""
    sys.path.insert(0, str(SEED_DIR))
    from seed_from_export import load_export, seed  # noqa: PLC0415
    manifest, cal, subjects, emb = load_export(export_dir)
    return seed(conn, manifest, cal, subjects, emb, activate=True)


def _gallery_stats(conn, mv):
    return conn.execute(
        "SELECT embeddings FROM v_gallery_stats WHERE model_version = %s", (mv,)
    ).fetchone()


class TestIdempotentSeed:
    def test_second_seed_same_counts(self, db_conn):
        register_vector(db_conn)
        mv = _load_export_and_seed(db_conn, MOCK_EXPORT)

        # First seed
        n1 = db_conn.execute(
            "SELECT count(*) FROM gallery_embeddings WHERE model_version = %s", (mv,)
        ).fetchone()[0]
        s1 = db_conn.execute("SELECT count(*) FROM subjects").fetchone()[0]

        # Second seed (idempotent)
        _load_export_and_seed(db_conn, MOCK_EXPORT)
        n2 = db_conn.execute(
            "SELECT count(*) FROM gallery_embeddings WHERE model_version = %s", (mv,)
        ).fetchone()[0]
        s2 = db_conn.execute("SELECT count(*) FROM subjects").fetchone()[0]

        assert n1 == 188
        assert n1 == n2, "Re-seed changed embedding count"
        assert s1 == s2, "Re-seed changed subject count"


class TestActivationSwap:
    def test_new_model_becomes_active_old_becomes_inactive(self, db_conn, tmp_path):
        register_vector(db_conn)
        # Seed the original mock
        _load_export_and_seed(db_conn, MOCK_EXPORT)

        # Build a second export directory with model_version mock-0.2
        export2 = tmp_path / "mock_export_v2"
        shutil.copytree(MOCK_EXPORT, export2)
        manifest = json.loads((export2 / "manifest.json").read_text())
        manifest["model_version"] = "mock-0.2"
        (export2 / "manifest.json").write_text(json.dumps(manifest))

        # Seed mock-0.2 (should activate it and deactivate mock-0.1)
        mv2 = _load_export_and_seed(db_conn, export2)
        assert mv2 == "mock-0.2"

        active = db_conn.execute("SELECT active_model_version()").fetchone()[0]
        assert active == "mock-0.2"

        inactive = db_conn.execute(
            "SELECT is_active FROM model_registry WHERE model_version = 'mock-0.1'"
        ).fetchone()
        assert inactive is not None and inactive[0] is False


class TestPurgeModel:
    def test_purge_removes_model_and_embeddings(self, db_conn, db_url, tmp_path):
        register_vector(db_conn)
        # Seed mock-0.1 first (active)
        _load_export_and_seed(db_conn, MOCK_EXPORT)

        # Seed a second model so we can purge the inactive one
        export2 = tmp_path / "mock_export_v2"
        shutil.copytree(MOCK_EXPORT, export2)
        manifest = json.loads((export2 / "manifest.json").read_text())
        manifest["model_version"] = "mock-purge-test"
        (export2 / "manifest.json").write_text(json.dumps(manifest))
        _load_export_and_seed(db_conn, export2)  # now mock-purge-test is active

        # Verify mock-0.1 embeddings exist
        n = db_conn.execute(
            "SELECT count(*) FROM gallery_embeddings WHERE model_version = 'mock-0.1'"
        ).fetchone()[0]
        assert n == 188

        # Commit the test data so the subprocess can see it
        # (db_conn is autocommit=True, so data is already visible)

        # Run purge_model.py against the test DB via subprocess
        import os
        env = os.environ.copy()
        env["DATABASE_URL"] = db_url
        result = subprocess.run(
            [sys.executable, str(DB_DIR / "seed" / "purge_model.py"),
             "--model-version", "mock-0.1"],
            capture_output=True, text=True, env=env,
        )
        assert result.returncode == 0, result.stderr

        n_after = db_conn.execute(
            "SELECT count(*) FROM gallery_embeddings WHERE model_version = 'mock-0.1'"
        ).fetchone()[0]
        assert n_after == 0

    def test_purge_refuses_active_model_without_force(self, db_conn, db_url):
        register_vector(db_conn)
        _load_export_and_seed(db_conn, MOCK_EXPORT)

        import os
        env = os.environ.copy()
        env["DATABASE_URL"] = db_url
        result = subprocess.run(
            [sys.executable, str(DB_DIR / "seed" / "purge_model.py"),
             "--model-version", "mock-0.1"],
            capture_output=True, text=True, env=env,
        )
        assert result.returncode != 0
        assert "active" in result.stderr.lower() or "force" in result.stderr.lower()

    def test_purge_active_model_with_force(self, db_conn, db_url, tmp_path):
        register_vector(db_conn)
        _load_export_and_seed(db_conn, MOCK_EXPORT)

        # Activate a different model first so we can force-purge mock-0.1
        export2 = tmp_path / "mock_export_v2"
        shutil.copytree(MOCK_EXPORT, export2)
        manifest = json.loads((export2 / "manifest.json").read_text())
        manifest["model_version"] = "mock-force-test"
        (export2 / "manifest.json").write_text(json.dumps(manifest))
        _load_export_and_seed(db_conn, export2)

        # Now force-purge mock-force-test (which is active)
        import os
        env = os.environ.copy()
        env["DATABASE_URL"] = db_url
        result = subprocess.run(
            [sys.executable, str(DB_DIR / "seed" / "purge_model.py"),
             "--model-version", "mock-force-test", "--force"],
            capture_output=True, text=True, env=env,
        )
        assert result.returncode == 0, result.stderr
