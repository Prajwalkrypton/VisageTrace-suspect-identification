"""
Live run monitor. Renders plots every 60 s and prints the latest epochs.csv row.
Usage:  python scripts/watch_run.py <run_dir>
Exit:   Ctrl+C
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visagetrace.eval.plots import render_run


def main():
    ap = argparse.ArgumentParser(description="Re-render run plots every 60 s.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()

    epochs_csv = args.run_dir / "epochs.csv"
    print(f"watching {args.run_dir} — Ctrl+C to stop")
    try:
        while True:
            render_run(args.run_dir)
            if epochs_csv.exists():
                lines = epochs_csv.read_text().splitlines()
                if len(lines) >= 2:
                    print(f"latest epoch: {lines[-1]}")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
