"""
scripts/41_train_fusion.py  --  Train and select the fusion method (Phase 4, M4.1).

Thin CLI around visagetrace.train.train_fusion.run_fusion. Loads the embedding cache from
scripts/40_embed_cache.py, evaluates F0a/F0b/F1/F2/F4 and the learned gate F3 on the 96
validation queries, applies the selection rule, writes export/fusion.json, the fusion run
directory, reports/fusion/ plots, and records the decision in docs/status/DECISIONS.md.

Run from model/:
    python scripts/41_train_fusion.py
    python scripts/41_train_fusion.py --cache weights/cache/embeddings.npz --name fusion
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from visagetrace.train.train_fusion import run_fusion


def _append_decision(summary: dict):
    """Append the fusion-method decision to docs/status/DECISIONS.md with the numbers."""
    dec = ROOT.parent / "docs" / "status" / "DECISIONS.md"
    res = summary["results"]
    chosen = summary["chosen"]
    best_pf = summary["best_parameter_free"]
    lines = [
        "",
        f"## D-F1 Fusion method: ship `{summary['fusion_json']['method']}` ({chosen})",
        f"_Decided {datetime.now():%Y-%m-%d} — run `{summary['run_id']}`_",
        "",
        "Selection rule (fixed in advance): ship the learned gate F3 only if its validation rank-1 "
        "beats the best parameter-free method (F1/F2/F4) by >= 2 of the 96 validation queries; "
        "otherwise ship the best parameter-free method; ties go to the simpler one.",
        "",
        "| Method | val rank-1 | rank-3 | AUC |",
        "|---|---|---|---|",
    ]
    for k in res:
        lines.append(f"| {k} | {res[k]['rank1']:.4f} | {res[k]['rank3']:.4f} | {res[k]['auc']:.4f} |")
    lines += [
        "",
        f"- Best parameter-free: **{best_pf}** (rank-1 {res[best_pf]['rank1']:.4f}).",
        f"- F3 gate rank-1: {res['F3 gate']['rank1']:.4f}; "
        f"margin needed: +{2/96:.4f} (2/96).",
        f"- F3 beats best-PF by {res['F3 gate']['rank1'] - res[best_pf]['rank1']:+.4f} -> "
        f"ship_gate = **{summary['ship_gate']}**.",
        f"- Chosen: **{chosen}** -> `export/fusion.json` = `{summary['fusion_json']}`.",
        f"- F2 grid (train rank-1): {summary['f2_grid']} -> w={summary['f2_w']}.",
        f"- F4 grid (train rank-1): {summary['f4_grid']} -> w_sketch={summary['f4_ws']}.",
        "",
    ]
    with open(dec, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"[fusion] decision appended -> {dec}")


def main():
    ap = argparse.ArgumentParser(description="Train/select fusion method (M4.1).")
    ap.add_argument("--cache", default="weights/cache/embeddings.npz")
    ap.add_argument("--name", default="fusion")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cache_path = ROOT / args.cache if not Path(args.cache).is_absolute() else Path(args.cache)
    if not cache_path.exists():
        sys.exit(f"cache not found: {cache_path} (run scripts/40_embed_cache.py first)")

    summary = run_fusion(cache_path, name=args.name, seed=args.seed)

    print("\n=== Fusion method comparison (validation, 96 queries, gallery 88) ===")
    print(f"{'method':24} {'rank1':>7} {'rank3':>7} {'rank5':>7} {'MRR':>7} {'AUC':>7} {'F1':>7}")
    for k, m in summary["results"].items():
        print(f"{k:24} {m['rank1']:7.4f} {m['rank3']:7.4f} {m['rank5']:7.4f} "
              f"{m['mrr']:7.4f} {m['auc']:7.4f} {m['f1']:7.4f}")
    print(f"\nBest parameter-free: {summary['best_parameter_free']}")
    print(f"Ship gate: {summary['ship_gate']}  ->  chosen: {summary['chosen']}")
    print(f"fusion.json: {summary['fusion_json']}")

    _append_decision(summary)
    print(f"\n[fusion] DONE -> run {summary['run_id']}")


if __name__ == "__main__":
    main()
