"""
Patch basicsr for torchvision >= 0.17, where torchvision.transforms.functional_tensor was removed.
Idempotent. Run once after installing basicsr:  python scripts/fix_basicsr.py

Target location in repo: model/scripts/fix_basicsr.py
"""

import importlib.util
import sys
from pathlib import Path

OLD = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
NEW = "from torchvision.transforms.functional import rgb_to_grayscale"


def main():
    spec = importlib.util.find_spec("basicsr")
    if spec is None or not spec.submodule_search_locations:
        print("FAIL basicsr is not installed")
        return 1
    target = Path(list(spec.submodule_search_locations)[0]) / "data" / "degradations.py"
    if not target.exists():
        print(f"FAIL {target} not found")
        return 1
    text = target.read_text()
    if NEW in text and OLD not in text:
        print(f"OK already patched: {target}")
        return 0
    if OLD not in text:
        print(f"WARN expected import line not found in {target}; inspect manually")
        return 1
    target.write_text(text.replace(OLD, NEW))
    print(f"OK patched {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
