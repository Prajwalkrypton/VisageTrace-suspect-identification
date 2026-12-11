"""
Master Phase 0 gate. Run from the repo root:   python docs/master_phase_0/tests/check_structure.py
Optional:   --db postgresql://visage:visage@localhost:5433/visagetrace   (also applies/inspects the schema)

Exit code 0 = PASS. Prints one line per check.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
DOCS = ROOT / "docs"
C = DOCS / "master_phase_0" / "material" / "contracts"
R = DOCS / "master_phase_0" / "material" / "required_files"

results = []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name:55s} {info}")


def same(a, b):
    if not (a.exists() and b.exists()):
        return False
    return hashlib.sha256(a.read_bytes()).digest() == hashlib.sha256(b.read_bytes()).digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    args = ap.parse_args()

    for d in ["docs", "model", "backend", "frontend", "database"]:
        check(f"folder {d}/", (ROOT / d).is_dir())
    check("dataset/ exists locally (not committed)", (ROOT / "dataset").is_dir(), "create it even if empty")

    copies = [
        (R / "CLAUDE.md", ROOT / "CLAUDE.md"),
        (R / "README.md", ROOT / "README.md"),
        (R / "gitignore.template", ROOT / ".gitignore"),
        (R / "env.example", ROOT / ".env.example"),
        (R / "docker-compose.yml", ROOT / "docker-compose.yml"),
        (C / "model_interface.py", ROOT / "model/visagetrace/interface.py"),
        (C / "api_schemas.py", ROOT / "backend/app/schemas/contract.py"),
        (C / "api_types.ts", ROOT / "frontend/src/api/types.ts"),
        (C / "db_schema.sql", ROOT / "database/migrations/001_init.sql"),
        (DOCS / "model/phase_0_environment/material/requirements-model.txt", ROOT / "model/requirements-model.txt"),
    ]
    for src, dst in copies:
        check(f"copy {dst.relative_to(ROOT)}", same(src, dst), "identical to docs source" if same(src, dst) else "missing or edited")

    for fx in sorted((C / "fixtures").glob("*.json")):
        check(f"fixture frontend/src/mocks/fixtures/{fx.name}", same(fx, ROOT / "frontend/src/mocks/fixtures" / fx.name))

    gi = (ROOT / ".gitignore").read_text() if (ROOT / ".gitignore").exists() else ""
    check(".gitignore ignores dataset/, .env, weights", all(s in gi for s in ["dataset/", ".env", "model/weights/"]))
    cm = (ROOT / "CLAUDE.md").read_text() if (ROOT / "CLAUDE.md").exists() else ""
    check("CLAUDE.md has the no-commit rule", "Never run `git commit`" in cm)

    for p in ["model/visagetrace/__init__.py", "model/pyproject.toml", "model/runs/RUNS.md", "model/export/manifest.json",
              "model/README.md", "backend/README.md", "backend/requirements.txt", "backend/app/__init__.py",
              "frontend/README.md", "database/README.md", "database/requirements.txt"]:
        check(f"file {p}", (ROOT / p).exists())
    for d in ["model/scripts", "model/configs", "model/tests", "model/reports", "database/seed", "database/ingest",
              "database/scripts", "database/tests"]:
        check(f"folder {d}/", (ROOT / d).is_dir())

    try:
        m = json.loads((ROOT / "model/export/manifest.json").read_text())
        check("export manifest placeholder is mock", m.get("mode") == "mock" and m.get("model_version") == "mock-0.1")
    except Exception as e:
        check("export manifest placeholder is mock", False, str(e))

    probe = (
        "import sys, builtins\n"
        "real = builtins.__import__\n"
        "def guard(name, *a, **k):\n"
        "    if name == 'torch' or name.startswith('torch.'):\n"
        "        raise ImportError('torch import attempted')\n"
        "    return real(name, *a, **k)\n"
        "builtins.__import__ = guard\n"
        "sys.path.insert(0, 'model')\n"
        "import numpy as np\n"
        "from visagetrace.interface import get_pipeline, STAGE_KEYS\n"
        "p = get_pipeline('mock')\n"
        "img = (np.random.default_rng(0).random((250, 200, 3)) * 255).astype('uint8')\n"
        "o = p.identify(img, img, 'auto')\n"
        "assert len(o.stages) == 7 and o.fused_embedding.shape == (512,)\n"
        "assert abs(float((o.fused_embedding ** 2).sum()) - 1) < 1e-4\n"
        "print('ok', o.fusion.method)\n"
    )
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    check("interface imports without torch, mock identify works", r.returncode == 0, (r.stdout or r.stderr).strip()[-120:])

    probe2 = (
        "import sys, json, glob\n"
        "sys.path.insert(0, 'backend')\n"
        "from app.schemas import contract as A\n"
        "A.IdentifyResponse.model_validate(json.load(open('frontend/src/mocks/fixtures/identify_response.json')))\n"
        "A.HealthResponse.model_validate(json.load(open('frontend/src/mocks/fixtures/health.json')))\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", probe2], capture_output=True, text=True)
    check("backend contract validates fixtures (needs pydantic)", r.returncode == 0, (r.stdout or r.stderr).strip()[-120:])

    for f in ["README.md", "PROGRESS.md", "DECISIONS.md", "logs/coordinator.md", "logs/model.md", "logs/backend.md",
              "logs/frontend.md", "logs/database.md"]:
        check(f"docs/status/{f}", (DOCS / "status" / f).exists())

    if args.db:
        try:
            import psycopg
            with psycopg.connect(args.db, autocommit=True, connect_timeout=10) as conn:
                cur = conn.cursor()
                cur.execute("SELECT to_regclass('public.subjects') IS NOT NULL")
                exists = cur.fetchone()[0]
                if not exists:
                    cur.execute((ROOT / "database/migrations/001_init.sql").read_text())
                cur.execute("SELECT version FROM schema_migrations")
                check("db schema 001_init applied", ("001_init",) in cur.fetchall())
                cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
                check("pgvector extension", cur.fetchone() is not None)
        except Exception as e:
            check("db reachable and schema applied", False, str(e)[:120])

    n_ok = sum(results)
    print(f"\nRESULT: {'PASS' if all(results) else 'FAIL'} ({n_ok}/{len(results)})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
