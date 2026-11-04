"""Latency check for POST /api/identify: sequential calls, then parallel ones. Needs the API running on --base-url."""
import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import httpx
import numpy as np


def png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    cv2.circle(img, (128, 128), 80, (200, 180, 160), -1)
    return cv2.imencode(".png", img)[1].tobytes()


def call(client: httpx.Client, n: int) -> float:
    t0 = time.perf_counter()
    r = client.post("/api/identify", files={"sketch": ("s.png", png(n), "image/png"), "cctv": ("c.png", png(n + 1000), "image/png")})
    r.raise_for_status()
    return (time.perf_counter() - t0) * 1000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--sequential", type=int, default=20)
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--p95-limit-ms", type=float, default=1500.0)
    a = ap.parse_args()
    with httpx.Client(base_url=a.base_url, timeout=60) as client:
        seq = sorted(call(client, i) for i in range(a.sequential))
        p50 = statistics.median(seq)
        p95 = seq[min(len(seq) - 1, int(round(0.95 * len(seq))) - 1)]
        print(f"sequential n={len(seq)} p50={p50:.0f} ms p95={p95:.0f} ms max={seq[-1]:.0f} ms")
        with ThreadPoolExecutor(a.parallel) as ex:
            par = list(ex.map(lambda i: call(client, 100 + i), range(a.parallel)))
        print(f"parallel n={len(par)} all ok, max={max(par):.0f} ms")
    ok = p95 < a.p95_limit_ms
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
