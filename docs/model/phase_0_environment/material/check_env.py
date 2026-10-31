"""
Environment + GPU capacity check. Run from model/:  python scripts/check_env.py

Prints PASS/FAIL per item and writes model/reports/env/env_report.json and env_report.md.
The U-Net probe measures the real peak VRAM and iterations/s for GAN 1.0 at batch 1, 2, 4, 8
with AMP, so the batch size in configs is chosen from measurement, not guesswork.

Target location in repo: model/scripts/check_env.py
"""

import importlib
import json
import platform
import sys
import time
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))
REPORT_DIR = MODEL_ROOT / "reports" / "env"

PACKAGES = ["numpy", "cv2", "PIL", "scipy", "sklearn", "skimage", "pandas", "matplotlib", "yaml", "tqdm",
            "tensorboard", "onnxruntime", "lpips", "torchmetrics", "facexlib", "basicsr", "gfpgan",
            "facenet_pytorch", "psycopg", "pgvector"]


def main():
    rep, ok = {"python": sys.version.split()[0], "platform": platform.platform()}, True

    def item(name, passed, info=""):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name:28s} {info}")
        rep[name] = {"pass": bool(passed), "info": info}

    item("python_3.10_to_3.12", (3, 10) <= sys.version_info[:2] <= (3, 12), rep["python"])
    for pkg in PACKAGES:
        try:
            m = importlib.import_module(pkg)
            item(f"import {pkg}", True, getattr(m, "__version__", ""))
        except Exception as e:
            item(f"import {pkg}", False, f"{type(e).__name__}: {e}"[:120])

    import torch
    item("torch", True, torch.__version__)
    cuda = torch.cuda.is_available()
    item("cuda_available", cuda, torch.version.cuda or "none")
    if cuda:
        p = torch.cuda.get_device_properties(0)
        vram = p.total_memory / 1e9
        item("gpu", True, f"{p.name} {vram:.1f} GB sm_{p.major}{p.minor}")
        rep["vram_total_gb"] = vram
        item("fp16_amp", True, f"bf16_supported={torch.cuda.is_bf16_supported()}")
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            a @ a
        torch.cuda.synchronize()
        tflops = 20 * 2 * 4096 ** 3 / (time.time() - t) / 1e12
        item("fp16_matmul_tflops", tflops > 1, f"{tflops:.1f}")

    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        item("onnxruntime_cuda_provider", "CUDAExecutionProvider" in prov or not cuda, ",".join(prov))
    except Exception as e:
        item("onnxruntime_cuda_provider", False, str(e))

    if cuda:
        from visagetrace.nets.unet_attn import UNetAttn          # created in Phase 0.2 from material
        from visagetrace.nets.patchgan import PatchDiscriminator
        probe = {}
        for bs in (1, 2, 4, 8):
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                g = UNetAttn(1, 3).cuda(); d = PatchDiscriminator(4).cuda()
                og = torch.optim.Adam(g.parameters(), 2e-4); od = torch.optim.Adam(d.parameters(), 2e-4)
                scaler = torch.amp.GradScaler("cuda")
                x = torch.randn(bs, 1, 256, 256, device="cuda"); y = torch.randn(bs, 3, 256, 256, device="cuda")
                t = None
                for it in range(8):
                    if it == 3:
                        torch.cuda.synchronize(); t = time.time()
                    with torch.autocast("cuda", dtype=torch.float16):
                        f = g(x)
                        ld = (d(x, y) - 1).pow(2).mean() + d(x, f.detach()).pow(2).mean()
                    od.zero_grad(); scaler.scale(ld).backward(); scaler.step(od)
                    with torch.autocast("cuda", dtype=torch.float16):
                        lg = (d(x, f) - 1).pow(2).mean() + (f - y).abs().mean() * 100
                    og.zero_grad(); scaler.scale(lg).backward(); scaler.step(og); scaler.update()
                torch.cuda.synchronize()
                ips = 5 * bs / (time.time() - t)
                probe[bs] = {"peak_gb": torch.cuda.max_memory_allocated() / 1e9, "img_per_s": ips}
                print(f"      batch {bs}: peak {probe[bs]['peak_gb']:.2f} GB, {ips:.1f} img/s")
                del g, d, og, od
            except torch.cuda.OutOfMemoryError:
                probe[bs] = {"oom": True}
                print(f"      batch {bs}: OOM")
                break
        rep["unet_probe"] = probe
        fits = [b for b, v in probe.items() if not v.get("oom") and v["peak_gb"] < 0.8 * rep["vram_total_gb"]]
        rec = max(fits) if fits else 1
        rep["recommended_batch_gan1"] = rec
        item("recommended_batch_gan1", bool(fits), str(rec))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "env_report.json").write_text(json.dumps(rep, indent=2, default=str))
    lines = ["# Environment report", "", f"Result: {'PASS' if ok else 'FAIL'}", "", "| item | pass | info |", "|---|---|---|"]
    for k, v in rep.items():
        if isinstance(v, dict) and "pass" in v:
            lines.append(f"| {k} | {'yes' if v['pass'] else 'NO'} | {v['info']} |")
    (REPORT_DIR / "env_report.md").write_text("\n".join(lines) + "\n")
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
