"""
CLI entry-point for synthetic CCTV generation. Delegates entirely to cctv_synth.main().
Run from model/ with the venv active:
    python scripts/11_make_cctv.py --photos ../dataset/processed/aligned/photos --out ../dataset/cctv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visagetrace.data.cctv_synth import main

if __name__ == "__main__":
    main()
