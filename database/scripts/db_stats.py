"""
Print a quick health summary: table row counts, index sizes, active model, latest ingested run.

    python scripts/db_stats.py

Reads DATABASE_URL from the environment or ../.env.
Target location: database/scripts/db_stats.py
"""

import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from migrate import database_url  # noqa: E402

TABLES = [
    "schema_migrations", "model_registry", "subjects", "gallery_embeddings",
    "queries", "query_results", "feedback",
    "train_runs", "train_metrics", "train_steps", "run_artifacts", "eval_reports",
]


def main():
    url = database_url()
    try:
        conn = psycopg.connect(url, autocommit=True)
    except Exception as e:
        sys.exit(f"FAIL: cannot connect: {e}")

    print("=== Table row counts ===")
    for table in TABLES:
        try:
            n = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            print(f"  {table:<30} {n:>8}")
        except Exception as e:
            print(f"  {table:<30} ERROR: {e}")

    print("\n=== Index sizes ===")
    rows = conn.execute("""
        SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid))
        FROM pg_stat_user_indexes
        WHERE schemaname = 'public'
        ORDER BY pg_relation_size(indexrelid) DESC
        LIMIT 10
    """).fetchall()
    for name, size in rows:
        print(f"  {name:<40} {size}")

    print("\n=== Active model ===")
    row = conn.execute(
        "SELECT model_version, mode, temperature, threshold FROM model_registry WHERE is_active"
    ).fetchone()
    if row:
        print(f"  {row[0]}  mode={row[1]}  T={row[2]}  thr={row[3]}")
    else:
        print("  (none active)")

    print("\n=== Gallery stats ===")
    for row in conn.execute("SELECT model_version, mode, is_active, embeddings, splits FROM v_gallery_stats").fetchall():
        print(f"  {row[0]}  mode={row[1]}  active={row[2]}  emb={row[3]}  splits={row[4]}")

    print("\n=== Latest training run ===")
    row = conn.execute(
        "SELECT run_id, phase, title, ingested_at FROM train_runs ORDER BY ingested_at DESC LIMIT 1"
    ).fetchone()
    if row:
        print(f"  {row[0]}  phase={row[1]}  title={row[2]}  ingested={row[3]}")
    else:
        print("  (no runs ingested)")

    conn.close()
    print("\nPASS")


if __name__ == "__main__":
    main()
