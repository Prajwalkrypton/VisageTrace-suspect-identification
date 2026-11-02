"""
Train GAN 2.0 (GFPGAN-restored CCTV -> clean face + occlusion mask).

Run from model/:
  python scripts/30_train_deocc.py --name v1
  python scripts/30_train_deocc.py --name smoke --max-epochs 3 --limit-ids 16 --eval-every 1
  python scripts/30_train_deocc.py --name v1_resume --resume runs/<run_id>/checkpoints/last.pth
"""

import argparse
import sys
from pathlib import Path

# Ensure stdout/stderr can handle any Unicode from matplotlib, PIL, or tqdm on Windows.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import yaml


def _parse():
    p = argparse.ArgumentParser(
        description="Train GAN 2.0 (CCTV deocclusion). Run from model/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default="configs/gan_cctv.yaml",
                   help="Path to YAML config (relative to model/ or absolute).")
    p.add_argument("--name", default="run",
                   help="Short tag appended to the run directory timestamp.")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="Override cfg.train.epochs.")
    p.add_argument("--limit-ids", type=int, default=None,
                   help="Use only the first N sorted train identities (smoke runs: 16).")
    p.add_argument("--resume", default=None,
                   help="Path to last.pth checkpoint to resume an interrupted run.")
    p.add_argument("--eval-every", type=int, default=None,
                   help="Override cfg.eval.every_epochs (evals per this many epochs).")
    p.add_argument("--no-aug", action="store_true",
                   help="Disable horizontal-flip augmentation.")
    p.add_argument("--eval-on-g", action="store_true",
                   help="Evaluate live G instead of EMA (short runs where EMA has not converged).")
    return p.parse_args()


def main():
    args = _parse()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = Path(__file__).resolve().parent.parent / cfg_path
    if not cfg_path.exists():
        sys.exit(f"Config not found: {cfg_path}")

    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)

    if args.eval_every is not None:
        cfg["eval"]["every_epochs"] = args.eval_every
    if args.no_aug:
        cfg.setdefault("data", {})["hflip"] = 0.0

    # Delayed import so that MODEL_MODE=mock can import this file without torch.
    from visagetrace.train.train_deocc import train_deocc

    run_dir = train_deocc(
        cfg=cfg,
        name=args.name,
        max_epochs=args.max_epochs,
        eval_every=args.eval_every,
        limit_ids=args.limit_ids,
        resume_ckpt=args.resume,
        eval_on_g=args.eval_on_g,
    )
    print(f"\nRun complete -> {run_dir}")


if __name__ == "__main__":
    main()
