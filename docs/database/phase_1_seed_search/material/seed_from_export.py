"""
Load a model export (real or mock, same format) into the database and make its model the active one.
Idempotent: re-running updates subjects and replaces embeddings for that model_version.

    python seed/seed_from_export.py --export ../model/export            # real (Integration)
    python seed/seed_from_export.py --export seed/mock_export           # mock
    python seed/seed_mock.py                                            # = make_mock_export + this, one command

Target location: database/seed/seed_from_export.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from migrate import database_url  # noqa: E402


def load_export(export_dir):
    d = Path(export_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    cal = json.loads((d / "calibration.json").read_text()) if (d / "calibration.json").exists() else {}
    with open(d / "gallery" / "subjects.csv") as fh:
        subjects = list(csv.DictReader(fh))
    emb = np.load(d / "gallery" / "embeddings.npy").astype(np.float32)
    if emb.shape != (len(subjects), 512):
        raise SystemExit(f"embeddings shape {emb.shape} does not match {len(subjects)} subjects x 512")
    norms = np.linalg.norm(emb, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise SystemExit(f"embeddings not L2-normalised (norm range {norms.min():.4f}..{norms.max():.4f})")
    return manifest, cal, subjects, emb


def seed(conn, manifest, cal, subjects, emb, activate=True):
    mv = manifest["model_version"]
    with conn.transaction():
        conn.execute("""INSERT INTO model_registry (model_version, mode, recognizer, temperature, threshold, notes)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (model_version) DO UPDATE SET mode = EXCLUDED.mode, recognizer = EXCLUDED.recognizer,
                          temperature = EXCLUDED.temperature, threshold = EXCLUDED.threshold, notes = EXCLUDED.notes""",
                     (mv, manifest.get("mode", "real"), manifest.get("recognizer", "unknown"),
                      float(cal.get("temperature", 0.05)), float(cal.get("threshold", 0.30)), json.dumps(manifest)))
        conn.execute("DELETE FROM gallery_embeddings WHERE model_version = %s", (mv,))
        for row, e in zip(subjects, emb):
            attrs = {k: v for k, v in row.items() if k in ("sex",) and v}
            sid = conn.execute("""INSERT INTO subjects (subject_code, display_name, split, photo_path, attributes)
                                  VALUES (%s, %s, %s, %s, %s)
                                  ON CONFLICT (subject_code) DO UPDATE SET display_name = EXCLUDED.display_name,
                                    split = EXCLUDED.split, photo_path = EXCLUDED.photo_path, attributes = EXCLUDED.attributes
                                  RETURNING id""",
                               (row["subject_code"], row["display_name"], row["split"], row["photo_file"],
                                json.dumps(attrs))).fetchone()[0]
            conn.execute("INSERT INTO gallery_embeddings (subject_id, model_version, emb, quality) VALUES (%s, %s, %s, %s)",
                         (sid, mv, e, 1.0))
        if activate:
            conn.execute("UPDATE model_registry SET is_active = FALSE WHERE is_active AND model_version <> %s", (mv,))
            conn.execute("UPDATE model_registry SET is_active = TRUE WHERE model_version = %s", (mv,))
    return mv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--no-activate", action="store_true")
    a = ap.parse_args()
    manifest, cal, subjects, emb = load_export(a.export)
    with psycopg.connect(database_url(), autocommit=True) as conn:
        register_vector(conn)
        mv = seed(conn, manifest, cal, subjects, emb, activate=not a.no_activate)
        n = conn.execute("SELECT count(*) FROM gallery_embeddings WHERE model_version = %s", (mv,)).fetchone()[0]
        active = conn.execute("SELECT active_model_version()").fetchone()[0]
    print(f"seeded {n} embeddings for {mv}; active model: {active}")


if __name__ == "__main__":
    main()
