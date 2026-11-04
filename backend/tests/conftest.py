import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.pool import db_manager  # noqa: E402
from app.main import app  # noqa: E402

FIXTURES_DIR = BACKEND_DIR.parent / "frontend" / "src" / "mocks" / "fixtures"


def _db_seeded() -> bool:
    try:
        with db_manager.get_connection() as conn:
            row = conn.execute("SELECT count(*) FROM gallery_embeddings WHERE model_version = active_model_version()").fetchone()
            return bool(row and row[0] > 0)
    except Exception:
        return False


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def db_ready(client) -> bool:
    return _db_seeded()


@pytest.fixture
def needs_db(db_ready):
    if not db_ready:
        pytest.skip("database not running or not seeded (docker compose up -d db; python database/scripts/reset_dev.py)")


def make_png(seed: int = 0, size: int = 256) -> bytes:
    """A noisy image with a few shapes so the mock pipeline sees a 'face' (std well above its blank-frame test)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 3, (200, 180, 160), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def make_image(fmt: str, size: int = 128) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (size, size), (120, 80, 40)).save(out, format=fmt)
    return out.getvalue()
