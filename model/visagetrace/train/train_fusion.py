"""
Fusion training and comparison (Phase 4).

Loads the embedding cache (scripts/40_embed_cache.py), evaluates the parameter-free fusion methods
(F0a sketch-only, F0b CCTV-only, F1 fixed alpha, F2 quality-aware grid, F4 score-level grid), trains
the learned per-dimension gate (F3), compares every method on the 96 validation queries, applies the
selection rule, writes export/fusion.json, a fusion run directory, and the plots listed in
docs/model/phase_4_fusion_export/context/01_fusion_calibration.md.

Selection rule (fixed in advance): ship F3 only if its val rank-1 beats the best of F1/F2/F4 by at
least 2 of the 96 validation queries (>= 2/96); otherwise ship the best parameter-free method; ties
go to the simpler method.

Entry point: run_fusion(cfg, ...) called by scripts/41_train_fusion.py.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from visagetrace import paths
from visagetrace.eval.metrics import verification_metrics
from visagetrace.nets.fusion import GateFusion
from visagetrace.train.common import RunDir, seed_everything

CELLS = ["none/clean", "none/degraded", "mask/clean", "mask/degraded",
         "glasses/clean", "glasses/degraded", "both/clean", "both/degraded"]

# 2 of the 96 validation queries.
SELECT_MARGIN = 2.0 / 96.0


def _norm_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ cache -> query arrays

def load_cache(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def build_split(cache: dict, split: str) -> dict:
    """Return per-query arrays for one split: es, ec (nan on miss), qs, qc, present_c, ids, cells."""
    sk_lookup = {str(i): (e, q) for i, e, q in zip(cache["sk_id"], cache["sk_emb"], cache["sk_q"])}
    mask = cache["cc_split"] == split
    ids = cache["cc_id"][mask]
    cells = cache["cc_cell"][mask]
    ec = cache["cc_emb"][mask].astype(np.float32)
    qc = cache["cc_q"][mask].astype(np.float32)
    present_c = cache["cc_detected"][mask].astype(bool)
    es = np.stack([sk_lookup[str(i)][0] for i in ids]).astype(np.float32)
    qs = np.stack([sk_lookup[str(i)][1] for i in ids]).astype(np.float32)
    # neutralise nan on missing CCTV rows so arithmetic is defined (present_c gates them out)
    ec = np.where(present_c[:, None], ec, 0.0)
    qc = np.where(present_c[:, None], qc, 0.0)
    return {"es": es, "ec": ec, "qs": qs, "qc": qc, "present_c": present_c,
            "present_s": np.ones(len(es), dtype=bool),
            "ids": ids.astype(str), "cells": cells.astype(str)}


# ------------------------------------------------------------------ fusion -> query vectors / scores

def _quality_scalar(q: np.ndarray) -> np.ndarray:
    return q.mean(axis=1)


def fuse_vectors(data: dict, method: str, w: float = 4.0, alpha: float = 0.5) -> np.ndarray:
    """Return a fused (Q, 512) query vector for the vector methods (F0a/F0b/F1/F2)."""
    es, ec, present = data["es"], data["ec"], data["present_c"]
    if method == "sketch":
        return _norm_rows(es)
    if method == "cctv":
        return _norm_rows(np.where(present[:, None], ec, np.nan))
    if method == "fixed":
        a = np.full(len(es), alpha, dtype=np.float32)
    elif method == "quality":
        a = 1.0 / (1.0 + np.exp(-w * (_quality_scalar(data["qs"]) - _quality_scalar(data["qc"]))))
    else:
        raise ValueError(method)
    a = np.where(present, a, 1.0)[:, None]          # missing CCTV -> sketch only
    return _norm_rows(a * es + (1 - a) * ec)


def scores_method(data: dict, gallery: np.ndarray, method: str,
                  w: float = 4.0, alpha: float = 0.5, w_sketch: float = 0.5,
                  gate: GateFusion | None = None, device=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (scores (Q, G), gate_values (Q, 512) or None). Missing rows score -1 where applicable."""
    es, ec, present = data["es"], data["ec"], data["present_c"]
    if method == "score":
        s_sketch = _norm_rows(es) @ gallery.T
        s_cctv = _norm_rows(np.where(present[:, None], ec, 0.0)) @ gallery.T
        s = np.where(present[:, None], w_sketch * s_sketch + (1 - w_sketch) * s_cctv, s_sketch)
        return s.astype(np.float32), None
    if method == "gate":
        gate.eval()
        with torch.no_grad():
            es_t = torch.from_numpy(es).to(device)
            ec_t = torch.from_numpy(ec).to(device)
            qs_t = torch.from_numpy(data["qs"]).to(device)
            qc_t = torch.from_numpy(data["qc"]).to(device)
            pc = torch.from_numpy(present).to(device)
            ps = torch.from_numpy(data.get("present_s", np.ones(len(es), dtype=bool))).to(device)
            fused, g = gate(es_t, ec_t, qs_t, qc_t, s_present=ps, c_present=pc)
        fused = fused.cpu().numpy()
        return (fused @ gallery.T).astype(np.float32), g.cpu().numpy()
    # vector methods
    fused = fuse_vectors(data, method, w=w, alpha=alpha)
    s = fused @ gallery.T
    if method == "cctv":
        s = np.where(present[:, None], s, -1.0)     # miss: wrong at every rank
    return s.astype(np.float32), None


# ------------------------------------------------------------------ metrics from a score matrix

def _true_ranks(scores: np.ndarray, q_ids: np.ndarray, gallery_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1)
    ranked = gallery_ids[order]
    hit = ranked == q_ids[:, None]
    # queries whose id is absent (shouldn't happen) or all-equal scores -> rank = G (miss)
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), scores.shape[1] - 1)
    return first + 1                                 # 1-based


def retrieval_from_scores(scores, q_ids, q_cells, gallery_ids, max_rank=20) -> dict:
    tr = _true_ranks(scores, q_ids, gallery_ids)
    G = scores.shape[1]
    out = {f"rank{k}": float((tr <= k).mean()) for k in (1, 3, 5, 10)}
    out["mrr"] = float((1.0 / tr).mean())
    out["cmc"] = [float((tr <= r).mean()) for r in range(1, min(max_rank, G) + 1)]
    out["true_rank_per_query"] = tr.tolist()
    cells = np.asarray(q_cells)
    out["per_cell_rank1"] = {c: float((tr[cells == c] == 1).mean()) for c in CELLS if (cells == c).any()}
    return out


def verification_from_scores(scores, q_ids, gallery_ids) -> dict:
    labels = (gallery_ids[None, :] == q_ids[:, None]).astype(np.int32).ravel()
    s = scores.ravel().astype(np.float64)
    return verification_metrics(s, labels)


# ------------------------------------------------------------------ F3 gate training

def train_gate(train_data: dict, val_data: dict, gallery: np.ndarray, gallery_ids: np.ndarray,
               train_bank_ids: list[str], run_dir: RunDir, device,
               epochs=200, lr=1e-3, wd=1e-3, batch=64, tau=0.05, patience=20) -> tuple[GateFusion, dict]:
    """Train GateFusion on the detected train pairs; select by val rank-1."""
    present = train_data["present_c"]
    es = train_data["es"][present]
    ec = train_data["ec"][present]
    qs = train_data["qs"][present]
    qc = train_data["qc"][present]
    ids = train_data["ids"][present]

    bank_idx = {k: i for i, k in enumerate(train_bank_ids)}
    target = np.array([bank_idx[i] for i in ids], dtype=np.int64)
    # InfoNCE bank: the 76 train-gallery embeddings, in train_bank_ids order (so target indexes it).
    gidx = {k: i for i, k in enumerate(gallery_ids)}
    bank = torch.from_numpy(gallery[[gidx[k] for k in train_bank_ids]].astype(np.float32)).to(device)

    ds = TensorDataset(torch.from_numpy(es), torch.from_numpy(ec),
                       torch.from_numpy(qs), torch.from_numpy(qc), torch.from_numpy(target))
    loader = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=False)

    gate = GateFusion().to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=wd)

    best = {"val_rank1": -1.0, "epoch": -1, "state": None, "val_rank3": 0.0}
    bad = 0
    epochs_log = []
    val_ids = val_data["ids"]
    for epoch in range(epochs):
        gate.train()
        tot = 0.0
        for e_s, e_c, q_s, q_c, tgt in loader:
            e_s, e_c, q_s, q_c, tgt = (x.to(device) for x in (e_s, e_c, q_s, q_c, tgt))
            fused, _ = gate(e_s, e_c, q_s, q_c)
            loss = F.cross_entropy(fused @ bank.t() / tau, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(tgt)
        train_loss = tot / len(ds)

        s_val, _ = scores_method(val_data, gallery, "gate", gate=gate, device=device)
        ret = retrieval_from_scores(s_val, val_ids, val_data["cells"], gallery_ids)
        epochs_log.append({"epoch": epoch, "train_loss": train_loss,
                           "val_rank1": ret["rank1"], "val_rank3": ret["rank3"]})
        if ret["rank1"] > best["val_rank1"] + 1e-6:
            best.update(val_rank1=ret["rank1"], val_rank3=ret["rank3"], epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in gate.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    # write epochs.csv
    import csv as _csv
    with open(run_dir.root / "epochs.csv", "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_rank1", "val_rank3"])
        w.writeheader()
        w.writerows(epochs_log)

    gate.load_state_dict(best["state"])
    return gate, best


# ------------------------------------------------------------------ plots

def _bar_methods_rank1(results: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results.keys())
    r1 = [results[n]["rank1"] for n in names]
    r3 = [results[n]["rank3"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(x - 0.2, r1, 0.4, label="rank-1", color="#2563eb")
    ax.bar(x + 0.2, r3, 0.4, label="rank-3", color="#93c5fd")
    for xi, v in zip(x - 0.2, r1):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Identification rate"); ax.set_ylim(0, 1.05)
    ax.set_title("Fusion methods — validation rank-1 / rank-3"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _heatmap_per_cell(results: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results.keys())
    m = np.array([[results[n]["per_cell_rank1"].get(c, np.nan) for c in CELLS] for n in names])
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(names) + 2))
    im = ax.imshow(m, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(CELLS)), CELLS, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(CELLS)):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                        color="white" if m[i, j] < 0.6 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.025); ax.set_title("Per-cell rank-1 by fusion method (val)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _bar_gate_by_cell(gate_vals: np.ndarray, cells: np.ndarray, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    means = [float(gate_vals[cells == c].mean()) if (cells == c).any() else np.nan for c in CELLS]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(range(len(CELLS)), means, color="#7c3aed")
    for i, v in enumerate(means):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, ls="--", color="#9ca3af", lw=0.8)
    ax.set_xticks(range(len(CELLS)), CELLS, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("mean gate weight on sketch"); ax.set_ylim(0, 1.0)
    ax.set_title("Learned gate: mean weight on the sketch per cell")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _bar_modality_missing(vals: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(vals.keys())
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar(range(len(names)), [vals[n] for n in names], color="#059669")
    for i, n in enumerate(names):
        ax.text(i, vals[n] + 0.01, f"{vals[n]:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("val rank-1"); ax.set_ylim(0, 1.05)
    ax.set_title("F3 gate with one modality removed vs single-branch baselines")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ------------------------------------------------------------------ main entry point

def run_fusion(cache_path: Path, name: str = "fusion", seed: int = 42) -> dict:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = load_cache(cache_path)
    gallery = cache["gallery_emb"].astype(np.float32)
    gallery_ids = cache["gallery_ids"].astype(str)
    train_bank_ids = sorted(str(i) for i in np.unique(cache["cc_id"][cache["cc_split"] == "train"]))

    train_data = build_split(cache, "train")
    val_data = build_split(cache, "val")
    val_ids = val_data["ids"]

    cfg = {"seed": seed, "cache": str(cache_path),
           "sketch_run": str(cache["sketch_run"]), "cctv_run": str(cache["cctv_run"]),
           "f3": {"lr": 1e-3, "wd": 1e-3, "batch": 64, "epochs": 200, "tau": 0.05,
                  "patience": 20, "modality_dropout": 0.15}}
    run_dir = RunDir(paths.RUNS, "M4", name, cfg)

    def _eval(method, **p):
        s, g = scores_method(val_data, gallery, method, device=device, **p)
        ret = retrieval_from_scores(s, val_ids, val_data["cells"], gallery_ids)
        ver = verification_from_scores(s, val_ids, gallery_ids)
        return {**ret, "auc": ver["auc"], "ap": ver["ap"], "f1": ver["f1"], "eer": ver["eer"],
                "roc": ver.get("roc"), "_scores": s, "_gate": g}

    def _train_rank1(method, **p):
        s, _ = scores_method(train_data, gallery, method, device=device, **p)
        return retrieval_from_scores(s, train_data["ids"], train_data["cells"], gallery_ids)["rank1"]

    # ---- F2 quality grid on train
    f2_grid = {w: _train_rank1("quality", w=float(w)) for w in (1, 2, 4, 8)}
    f2_w = max(f2_grid, key=f2_grid.get)
    # ---- F4 score grid on train
    f4_grid = {ws: _train_rank1("score", w_sketch=float(ws)) for ws in (0.3, 0.4, 0.5, 0.6, 0.7)}
    f4_ws = max(f4_grid, key=f4_grid.get)

    # ---- F3 gate
    gate, f3_best = train_gate(train_data, val_data, gallery, gallery_ids, train_bank_ids,
                               run_dir, device, **{k: cfg["f3"][k] for k in
                                                   ("epochs", "lr", "wd", "batch", "tau", "patience")})

    # ---- evaluate all on validation
    results = {
        "F0a sketch": _eval("sketch"),
        "F0b cctv": _eval("cctv"),
        "F1 fixed": _eval("fixed", alpha=0.5),
        f"F2 quality (w={f2_w})": _eval("quality", w=float(f2_w)),
        f"F4 score (ws={f4_ws})": _eval("score", w_sketch=float(f4_ws)),
        "F3 gate": _eval("gate", gate=gate),
    }

    # ---- selection rule
    pf_keys = ["F1 fixed", f"F2 quality (w={f2_w})", f"F4 score (ws={f4_ws})"]
    pf_rank1 = {k: results[k]["rank1"] for k in pf_keys}
    # tie-break preference: simpler first (F1 < F2 < F4)
    pf_order = {"F1 fixed": 0, f"F2 quality (w={f2_w})": 1, f"F4 score (ws={f4_ws})": 2}
    best_pf = max(pf_keys, key=lambda k: (pf_rank1[k], -pf_order[k]))
    f3_r1 = results["F3 gate"]["rank1"]
    ship_gate = f3_r1 >= pf_rank1[best_pf] + SELECT_MARGIN

    method_map = {"F1 fixed": "fixed", f"F2 quality (w={f2_w})": "quality",
                  f"F4 score (ws={f4_ws})": "score", "F3 gate": "gate"}
    chosen = "F3 gate" if ship_gate else best_pf
    fusion_json = {"method": method_map[chosen], "alpha": 0.5, "w": float(f2_w), "w_sketch": float(f4_ws)}

    # ---- plots (into run dir and reports/fusion)
    reports_dir = paths.REPORTS / "fusion"
    for out_dir in (run_dir.root / "plots", reports_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        _bar_methods_rank1(results, out_dir / "fusion_methods_rank1.png")
        _heatmap_per_cell(results, out_dir / "fusion_per_cell.png")
        from visagetrace.eval.plots import plot_cmc, plot_roc
        plot_cmc({k: results[k]["cmc"] for k in results}, out_dir / "fusion_cmc.png",
                 title="CMC — fusion methods (val)")
        roc_dict = {k: {**results[k]["roc"], "auc": results[k]["auc"]}
                    for k in results if results[k].get("roc")}
        if roc_dict:
            plot_roc(roc_dict, out_dir / "fusion_roc.png", title="ROC — fusion methods (val)")
        # gate-by-cell + modality-missing (F3)
        _bar_gate_by_cell(results["F3 gate"]["_gate"].mean(axis=1), val_data["cells"],
                          out_dir / "gate_by_cell.png")
        s_s, _ = scores_method(_drop_modality(val_data, drop="cctv"), gallery, "gate", gate=gate, device=device)
        s_c, _ = scores_method(_drop_modality(val_data, drop="sketch"), gallery, "gate", gate=gate, device=device)
        mm = {
            "F3 sketch-only": retrieval_from_scores(s_s, val_ids, val_data["cells"], gallery_ids)["rank1"],
            "F0a sketch": results["F0a sketch"]["rank1"],
            "F3 cctv-only": retrieval_from_scores(s_c, val_ids, val_data["cells"], gallery_ids)["rank1"],
            "F0b cctv": results["F0b cctv"]["rank1"],
        }
        _bar_modality_missing(mm, out_dir / "modality_missing.png")

    # ---- save gate weights + eval payload + fusion.json
    torch.save(gate.state_dict(), run_dir.root / "checkpoints" / "fusion_gate.pth")
    paths.EXPORT.mkdir(parents=True, exist_ok=True)
    (paths.EXPORT / "fusion.json").write_text(json.dumps(fusion_json, indent=2))
    if fusion_json["method"] == "gate":
        (paths.EXPORT / "fusion_gate.pth").parent.mkdir(parents=True, exist_ok=True)
        torch.save(gate.state_dict(), paths.EXPORT / "fusion_gate.pth")

    summary = {
        "run_id": run_dir.run_id,
        "f2_grid": f2_grid, "f2_w": float(f2_w),
        "f4_grid": {str(k): v for k, v in f4_grid.items()}, "f4_ws": float(f4_ws),
        "f3_best_epoch": f3_best["epoch"], "f3_val_rank1": f3_best["val_rank1"],
        "results": {k: {m: results[k][m] for m in ("rank1", "rank3", "rank5", "mrr", "auc", "f1")}
                    for k in results},
        "per_cell": {k: results[k]["per_cell_rank1"] for k in results},
        "best_parameter_free": best_pf, "ship_gate": bool(ship_gate),
        "select_margin_queries": 2, "chosen": chosen, "fusion_json": fusion_json,
        "modality_missing": mm,
    }
    (run_dir.root / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def _drop_modality(data: dict, drop: str) -> dict:
    """Return a copy with one modality marked absent, so the gate falls back to the other branch."""
    d = dict(data)
    if drop == "cctv":
        d["present_c"] = np.zeros(len(data["ids"]), dtype=bool)
    elif drop == "sketch":
        d["present_s"] = np.zeros(len(data["ids"]), dtype=bool)
    return d
