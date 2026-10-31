"""
One command for teammates: placeholder photos + mock export + seed + activate mock-0.1.

    cd database && python seed/seed_mock.py

Target location: database/seed/seed_mock.py
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    subprocess.run([sys.executable, str(HERE / "make_mock_export.py")], check=True)
    subprocess.run([sys.executable, str(HERE / "seed_from_export.py"), "--export", str(HERE / "mock_export")], check=True)


if __name__ == "__main__":
    main()
