import json
from pathlib import Path
import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
DEMO_DIR = BACKEND_DIR / "media" / "demo_mock"
DEMO_DIR.mkdir(parents=True, exist_ok=True)


def draw_face(is_sketch: bool, condition: str) -> np.ndarray:
    img = np.ones((256, 256, 3), dtype=np.uint8) * (240 if is_sketch else 180)
    color = (50, 50, 50) if is_sketch else (140, 100, 80)

    # Face contour
    cv2.ellipse(img, (128, 130), (70, 95), 0, 0, 360, color, 2 if is_sketch else -1)

    # Eyes
    eye_color = (20, 20, 20)
    cv2.circle(img, (95, 110), 10, eye_color, -1 if not is_sketch else 2)
    cv2.circle(img, (161, 110), 10, eye_color, -1 if not is_sketch else 2)

    # Nose
    cv2.line(img, (128, 120), (128, 145), eye_color, 2)
    cv2.line(img, (128, 145), (135, 145), eye_color, 2)

    # Mouth
    cv2.ellipse(img, (128, 175), (25, 10), 0, 0, 180, (40, 40, 150) if not is_sketch else (20, 20, 20), 2)

    if not is_sketch:
        if "glasses" in condition:
            cv2.rectangle(img, (80, 95), (115, 125), (30, 30, 30), 3)
            cv2.rectangle(img, (141, 95), (176, 125), (30, 30, 30), 3)
            cv2.line(img, (115, 110), (141, 110), (30, 30, 30), 3)

        if "mask" in condition:
            cv2.rectangle(img, (85, 150), (171, 210), (220, 220, 220), -1)
            cv2.rectangle(img, (85, 150), (171, 210), (100, 100, 100), 2)

        if "blur" in condition or "degraded" in condition:
            img = cv2.GaussianBlur(img, (9, 9), 3.0)

    return img


def main():
    samples = []
    conditions = [
        ("clean", "Subject 001, clean"),
        ("glasses", "Subject 002, glasses"),
        ("mask", "Subject 003, surgical mask"),
        ("blur", "Subject 004, blurred CCTV"),
        ("mask+degraded", "Subject 005, mask + degraded"),
        ("glasses+degraded", "Subject 006, glasses + degraded"),
    ]

    for idx, (cond, title) in enumerate(conditions, start=1):
        subj_code = f"s-{idx:03d}"
        sketch_file = f"demo_{subj_code}_sketch.png"
        cctv_file = f"demo_{subj_code}_cctv.png"

        sketch_img = draw_face(is_sketch=True, condition="clean")
        cctv_img = draw_face(is_sketch=False, condition=cond)

        cv2.imwrite(str(DEMO_DIR / sketch_file), sketch_img)
        cv2.imwrite(str(DEMO_DIR / cctv_file), cctv_img)

        samples.append({
            "id": f"demo-{idx}",
            "title": title,
            "sketch_url": f"/media/demo/{sketch_file}",
            "cctv_url": f"/media/demo/{cctv_file}",
            "condition": cond,
            "expected_subject_code": subj_code,
        })

    json_path = DEMO_DIR / "demo_samples.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    print(f"Generated {len(samples)} demo samples in {DEMO_DIR}")


if __name__ == "__main__":
    main()

