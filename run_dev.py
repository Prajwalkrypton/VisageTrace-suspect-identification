"""
Start the whole system with one command (Windows, macOS, Linux):

    python run_dev.py                # db + backend + frontend, mode from .env
    python run_dev.py --no-frontend
    python run_dev.py --backend-venv model/.venv     # real mode on the GPU laptop
    python run_dev.py --backend-port 8010            # if port 8000 is unavailable on this host

Starts `docker compose up -d db`, waits for it to be healthy, runs pending migrations, then starts uvicorn (8000 by
default) and the Vite dev server (5173) as child processes with prefixed, interleaved logs. Ctrl+C stops both children.
If the backend port is changed, the frontend is told about it via VITE_API_BASE so the two stay wired together.

Target location: repo root, run_dev.py
"""

import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIN = platform.system() == "Windows"


def venv_python(venv):
    p = Path(venv) / ("Scripts/python.exe" if WIN else "bin/python")
    if not p.exists():
        sys.exit(f"venv python not found: {p}")
    return str(p)


def pump(proc, tag):
    for line in iter(proc.stdout.readline, b""):
        sys.stdout.write(f"[{tag}] {line.decode(errors='replace')}")
        sys.stdout.flush()


def wait_db(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Health.Status}}", "visagetrace-db"],
                           capture_output=True, text=True)
        if r.stdout.strip() == "healthy":
            return True
        time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend-venv", default="backend/.venv")
    ap.add_argument("--db-venv", default=None, help="defaults to the backend venv")
    ap.add_argument("--backend-port", type=int, default=8000, help="host port for the backend (default 8000)")
    ap.add_argument("--no-frontend", action="store_true")
    ap.add_argument("--no-db", action="store_true")
    a = ap.parse_args()

    if not (ROOT / ".env").exists():
        sys.exit("missing .env (copy .env.example)")
    if not a.no_db:
        if not shutil.which("docker"):
            sys.exit("docker not found")
        subprocess.run(["docker", "compose", "up", "-d", "db"], cwd=ROOT, check=True)
        if not wait_db():
            sys.exit("database did not become healthy in 90 s")
        py_db = venv_python(a.db_venv or a.backend_venv)
        subprocess.run([py_db, "scripts/migrate.py"], cwd=ROOT / "database", check=True)

    procs = []
    py = venv_python(a.backend_venv)
    be = subprocess.Popen([py, "-m", "uvicorn", "app.main:app", "--port", str(a.backend_port)], cwd=ROOT / "backend",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0)
    procs.append(("backend", be))
    if not a.no_frontend:
        npm = "npm.cmd" if WIN else "npm"
        fe_env = {**os.environ, "VITE_PROXY_TARGET": f"http://127.0.0.1:{a.backend_port}"}
        fe = subprocess.Popen([npm, "run", "dev"], cwd=ROOT / "frontend", stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, env=fe_env,
                              creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0)
        procs.append(("frontend", fe))
    for tag, p in procs:
        threading.Thread(target=pump, args=(p, tag), daemon=True).start()
    print(f"backend http://localhost:{a.backend_port}/docs   frontend http://localhost:5173   (Ctrl+C to stop)")
    try:
        while all(p.poll() is None for _, p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for _, p in procs:
            if p.poll() is None:
                p.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGINT)
        for _, p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
    codes = {tag: p.returncode for tag, p in procs}
    print("stopped", codes)


if __name__ == "__main__":
    main()
