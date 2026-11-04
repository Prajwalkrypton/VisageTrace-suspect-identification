import json
from pathlib import Path
from typing import List
from fastapi import APIRouter
from app.config import settings
from app.schemas.contract import DemoSample

router = APIRouter(tags=["demo"])


@router.get("/api/demo/samples", response_model=List[DemoSample])
def get_demo_samples() -> List[DemoSample]:
    json_path = Path(settings.demo_root) / "demo_samples.json"
    if not json_path.is_file():
        return []

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [DemoSample(**item) for item in data]
    except Exception:
        return []

