"""
Remove a model version and all its gallery embeddings from the database.
Refuses to purge the currently active model unless --force is passed.

    python seed/purge_model.py --model-version mock-0.1
    python seed/purge_model.py --model-version mock-0.1 --force

Target location: database/seed/purge_model.py
"""

import argparse
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from migrate import database_url  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-version", required=True)
    ap.add_argument("--force", action="store_true",
                    help="Allow purging the currently active model")
    a = ap.parse_args()
    mv = a.model_version

    with psycopg.connect(database_url(), autocommit=True) as conn:
        row = conn.execute(
            "SELECT is_active FROM model_registry WHERE model_version = %s", (mv,)
        ).fetchone()
        if row is None:
            sys.exit(f"model_version '{mv}' not found in model_registry")

        is_active = row[0]
        if is_active and not a.force:
            sys.exit(
                f"'{mv}' is the active model; add --force to purge it anyway"
            )

        with conn.transaction():
            # gallery_embeddings cascade-deletes with model_registry ON DELETE CASCADE
            conn.execute("DELETE FROM model_registry WHERE model_version = %s", (mv,))

        print(f"purged model_version '{mv}' (was active: {is_active})")


if __name__ == "__main__":
    main()
