"""
Train GAN 1.0 (sketch -> photo).

Run from model/:
  python scripts/20_train_sketch.py --stage finetune --name v1
  python scripts/20_train_sketch.py --stage finetune --name smoke --max-epochs 4 --limit-ids 16 --eval-every 2
  python scripts/20_train_sketch.py --stage finetune --name overfit --max-epochs 60 --limit-ids 8 --eval-every 10
  python scripts/20_train_sketch.py --stage finetune --name v1_resume --resume runs/<run_id>/checkpoints/last.pth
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
        description="Train GAN 1.0 (sketch->photo). Run from model/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default="configs/gan_sketch.yaml",
                   help="Path to YAML config (relative to model/ or absolute).")
    p.add_argument("--stage", default="finetune", choices=["pretrain", "finetune"],
                   help="Training stage: pretrain on CelebA pseudo-sketches, "
                        "finetune on CUHK 76 pairs.")
    p.add_argument("--name", default="run",
                   help="Short tag appended to the run directory timestamp.")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="Override cfg[stage].max_epochs.")
    p.add_argument("--limit-ids", type=int, default=None,
                   help="Use only the first N sorted train identities. "
                        "Useful for smoke runs (16) and overfit sanity checks (8).")
    p.add_argument("--resume", default=None,
                   help="Path to last.pth checkpoint to resume an interrupted run.")
    p.add_argument("--eval-every", type=int, default=None,
                   help="Override cfg.eval.every_epochs (evals per this many epochs).")
    p.add_argument("--no-aug", action="store_true",
                   help="Disable data augmentation (for overfit sanity checks).")
    p.add_argument("--eval-on-g", action="store_true",
                   help="Evaluate live G instead of EMA (for short overfit runs "
                        "where EMA has not converged).")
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
        cfg["data"]["augment"] = False

    # Delayed import so that MODEL_MODE=mock can import this file without torch.
    from visagetrace.train.train_sketch import train_sketch

    run_dir = train_sketch(
        cfg=cfg,
        stage=args.stage,
        name=args.name,
        max_epochs=args.max_epochs,
        limit_ids=args.limit_ids,
        resume_ckpt=args.resume,
        eval_on_g=args.eval_on_g,
    )
    print(f"\nRun complete -> {run_dir}")


if __name__ == "__main__":
    main()
