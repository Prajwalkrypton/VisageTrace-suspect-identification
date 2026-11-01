"""
CLI entry-point for synthetic CCTV generation.

Run from inside model/:
    python scripts/11_make_cctv.py --photos ../dataset/processed/aligned/photos \\
        --out ../dataset/cctv --splits ../dataset/splits/splits.json \\
        --models-dir weights/pretrained --preview 8

Multiprocessing on Windows requires that main() is called only under the
if __name__ == "__main__" guard; workers re-import this module.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visagetrace.data.cctv_synth import main  # noqa: E402

if __name__ == "__main__":
    main()
