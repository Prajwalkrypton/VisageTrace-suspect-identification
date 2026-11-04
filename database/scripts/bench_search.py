"""
Benchmark search_gallery at two gallery sizes (188 and 5,000 rows).
Measures p50/p95 latency for sequential scan and HNSW, and HNSW recall@3 vs exact.
Cleans up the temporary bench rows afterwards.

    python scripts/bench_search.py

Reads DATABASE_URL from the environment or ../.env. Prints a markdown table and
writes the result into database/README.md under the "Search benchmark" heading.

Target location: database/scripts/bench_search.py
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DB_DIR / "scripts"))
from migrate import database_url  # noqa: E402

BENCH_MODEL = "bench"
N_QUERIES = 200
N_EXTRA = 4812  # 188 + 4812 = 5000


def _unit(v):
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def _random_units(n, dim=512, seed=42):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / (norms + 1e-12)


def _measure(conn, queries, enable_seqscan: bool, n_queries=N_QUERIES):
    scan_flag = "on" if enable_seqscan else "off"
    conn.execute(f"SET enable_seqscan = {scan_flag}")
    latencies = []
    for q in queries[:n_queries]:
        t0 = time.perf_counter()
        conn.execute(
            "SELECT subject_id FROM search_gallery(%s::vector, 3::int, %s)",
            (q.tolist(), BENCH_MODEL),
        ).fetchall()
        latencies.append((time.perf_counter() - t0) * 1000)
    conn.execute("SET enable_seqscan = on")
    return latencies


def _recall_at_3(conn, queries, n_queries=100):
    """Compare HNSW results (seqscan off) against exact results (seqscan on)."""
    hits = 0
    for q in queries[:n_queries]:
        conn.execute("SET enable_seqscan = on")
        exact_ids = {r[0] for r in conn.execute(
            "SELECT subject_id FROM search_gallery(%s::vector, 3::int, %s)",
            (q.tolist(), BENCH_MODEL),
        ).fetchall()}
        conn.execute("SET enable_seqscan = off")
        hnsw_ids = {r[0] for r in conn.execute(
            "SELECT subject_id FROM search_gallery(%s::vector, 3::int, %s)",
            (q.tolist(), BENCH_MODEL),
        ).fetchall()}
        hits += len(hnsw_ids & exact_ids)
    conn.execute("SET enable_seqscan = on")
    return hits / (n_queries * 3)


def _p(latencies, pct):
    return float(np.percentile(latencies, pct))


def main():
    url = database_url()
    queries = _random_units(N_QUERIES + 100, seed=77)

    with psycopg.connect(url, autocommit=True) as conn:
        register_vector(conn)

        # Ensure the bench model exists
        conn.execute("""
            INSERT INTO model_registry (model_version, mode, recognizer)
            VALUES (%s, 'mock', 'bench-recognizer')
            ON CONFLICT (model_version) DO NOTHING
        """, (BENCH_MODEL,))

        # --- 188-row gallery (use existing mock-0.1 embeddings copied to bench) ---
        rows = conn.execute("""
            SELECT emb FROM gallery_embeddings g
            JOIN subjects s ON s.id = g.subject_id
            WHERE g.model_version = (SELECT model_version FROM model_registry WHERE is_active LIMIT 1)
            ORDER BY s.id
        """).fetchall()

        if not rows:
            sys.exit("No active gallery found. Run seed_mock.py first.")

        existing_embs = np.array([np.array(r[0]) if hasattr(r[0], '__iter__') else r[0].to_numpy()
                                  for r in rows], dtype=np.float32)

        # Copy existing embeddings to bench model (188 rows)
        conn.execute("DELETE FROM gallery_embeddings WHERE model_version = %s", (BENCH_MODEL,))
        subject_ids = conn.execute(
            "SELECT id FROM subjects ORDER BY id LIMIT %s", (len(existing_embs),)
        ).fetchall()
        for (sid,), emb in zip(subject_ids, existing_embs):
            conn.execute(
                "INSERT INTO gallery_embeddings (subject_id, model_version, emb) VALUES (%s, %s, %s::vector)"
                " ON CONFLICT DO NOTHING",
                (sid, BENCH_MODEL, emb.tolist()),
            )

        lats_188_seq = _measure(conn, queries, enable_seqscan=True)
        lats_188_hnsw = _measure(conn, queries, enable_seqscan=False)
        recall_188 = _recall_at_3(conn, queries)

        # --- 5,000-row gallery (add 4,812 extra subjects + embeddings under bench) ---
        extra_embs = _random_units(N_EXTRA, seed=99)
        for i, emb in enumerate(extra_embs):
            code = f"bench-{i:05d}"
            sid = conn.execute("""
                INSERT INTO subjects (subject_code, display_name, split, photo_path)
                VALUES (%s, %s, 'distractor', 'placeholder.jpg')
                ON CONFLICT (subject_code) DO UPDATE SET subject_code = EXCLUDED.subject_code
                RETURNING id
            """, (code, f"Bench {i:05d}")).fetchone()[0]
            conn.execute(
                "INSERT INTO gallery_embeddings (subject_id, model_version, emb) VALUES (%s, %s, %s::vector)"
                " ON CONFLICT DO NOTHING",
                (sid, BENCH_MODEL, emb.tolist()),
            )

        lats_5k_seq = _measure(conn, queries, enable_seqscan=True)
        lats_5k_hnsw = _measure(conn, queries, enable_seqscan=False)
        recall_5k = _recall_at_3(conn, queries)

        # --- Cleanup ---
        conn.execute("DELETE FROM gallery_embeddings WHERE model_version = %s", (BENCH_MODEL,))
        conn.execute("DELETE FROM subjects WHERE subject_code LIKE 'bench-%'")
        conn.execute("DELETE FROM model_registry WHERE model_version = %s", (BENCH_MODEL,))
        print("bench rows deleted")

    # Build table
    rows_table = [
        ("188", "seq scan", f"{_p(lats_188_seq, 50):.2f}", f"{_p(lats_188_seq, 95):.2f}", f"{recall_188:.3f}"),
        ("188", "HNSW",     f"{_p(lats_188_hnsw, 50):.2f}", f"{_p(lats_188_hnsw, 95):.2f}", f"{recall_188:.3f}"),
        ("5000", "seq scan", f"{_p(lats_5k_seq, 50):.2f}", f"{_p(lats_5k_seq, 95):.2f}", f"{recall_5k:.3f}"),
        ("5000", "HNSW",     f"{_p(lats_5k_hnsw, 50):.2f}", f"{_p(lats_5k_hnsw, 95):.2f}", f"{recall_5k:.3f}"),
    ]
    header = "| Gallery size | Method | p50 (ms) | p95 (ms) | recall@3 |"
    sep    = "|---|---|---|---|---|"
    lines  = [header, sep] + [
        f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |"
        for r in rows_table
    ]
    table_md = "\n".join(lines)
    print("\n" + table_md + "\n")

    # Patch README.md
    readme = DB_DIR / "README.md"
    content = readme.read_text()
    heading = "## Search benchmark"
    if heading in content:
        before = content[:content.index(heading)]
        after_heading = content[content.index(heading) + len(heading):]
        # Find end of the existing table block (next ## heading or end of file)
        next_heading = after_heading.find("\n## ", 1)
        if next_heading == -1:
            after_table = ""
        else:
            after_table = after_heading[next_heading:]
        new_content = before + heading + "\n\n" + table_md + "\n" + after_table
    else:
        new_content = content + "\n\n" + heading + "\n\n" + table_md + "\n"
    readme.write_text(new_content)
    print(f"README.md updated with benchmark results")


if __name__ == "__main__":
    main()
