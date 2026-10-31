"""
Training utilities shared by every VisageTrace trainer.

RunDir          model/runs/<run_id>/ with config.yaml, steps.csv, epochs.csv, eval/, plots/,
                samples/, checkpoints/, anomalies.md, summary.json
MetricLogger    step-level and epoch-level CSV logging (+ TensorBoard if available)
EMA             exponential moving average of generator weights
AnomalyMonitor  checks the rules in docs/model/shared/anomaly_playbook.md after every eval
append_registry adds one row per finished run to model/runs/RUNS.md

Target location in repo: model/visagetrace/train/common.py
"""

import csv
import copy
import datetime as dt
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class RunDir:
    def __init__(self, runs_root, phase, name, config):
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
        self.run_id = f"{stamp}_{phase}_{name}"
        self.root = Path(runs_root) / self.run_id
        for sub in ("eval", "plots", "samples", "checkpoints"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        import yaml
        (self.root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    def path(self, *parts):
        return self.root.joinpath(*parts)


class MetricLogger:
    """Wide CSVs. New columns are allowed: the file is rewritten with the union header."""

    def __init__(self, run_dir, use_tensorboard=True):
        self.run_dir = Path(run_dir)
        self.rows = {"steps": [], "epochs": []}
        self.tb = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(self.run_dir / "tb"))
            except Exception:
                self.tb = None

    def _write(self, kind):
        rows = self.rows[kind]
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(self.run_dir / f"{kind}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    def log_step(self, step, **values):
        row = {"step": step, **{k: float(v) for k, v in values.items()}}
        self.rows["steps"].append(row)
        if self.tb:
            for k, v in values.items():
                self.tb.add_scalar(f"step/{k}", float(v), step)
        if len(self.rows["steps"]) % 50 == 0:
            self._write("steps")

    def log_epoch(self, epoch, **values):
        row = {"epoch": epoch, **{k: (float(v) if v is not None else math.nan) for k, v in values.items()}}
        self.rows["epochs"].append(row)
        if self.tb:
            for k, v in values.items():
                if v is not None:
                    self.tb.add_scalar(f"epoch/{k}", float(v), epoch)
        self._write("epochs")
        self._write("steps")

    def save_eval(self, epoch, payload):
        with open(self.run_dir / "eval" / f"epoch_{epoch:04d}.json", "w") as fh:
            json.dump(payload, fh)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


def grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().float().norm(2).item() ** 2
    return total ** 0.5


def vram_stats():
    if not torch.cuda.is_available():
        return {"vram_alloc_gb": 0.0, "vram_peak_gb": 0.0}
    return {"vram_alloc_gb": torch.cuda.memory_allocated() / 1e9,
            "vram_peak_gb": torch.cuda.max_memory_allocated() / 1e9}


def save_checkpoint(path, **objs):
    state = {}
    for k, v in objs.items():
        state[k] = v.state_dict() if hasattr(v, "state_dict") else v
    torch.save(state, path)


def load_checkpoint(path, map_location="cpu", **objs):
    state = torch.load(path, map_location=map_location, weights_only=False)
    for k, v in objs.items():
        if k in state and hasattr(v, "load_state_dict"):
            v.load_state_dict(state[k])
    return state


class EarlyStopping:
    def __init__(self, patience=6, mode="max", min_delta=1e-4):
        self.patience, self.mode, self.min_delta = patience, mode, min_delta
        self.best, self.bad = None, 0

    def step(self, value):
        """Returns (is_best, should_stop)."""
        better = (self.best is None or
                  (value > self.best + self.min_delta if self.mode == "max" else value < self.best - self.min_delta))
        if better:
            self.best, self.bad = value, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience


class AnomalyMonitor:
    """Implements docs/model/shared/anomaly_playbook.md. Call check() after every eval."""

    def __init__(self, run_dir):
        self.path = Path(run_dir) / "anomalies.md"
        self.history = []

    def check(self, epoch, m):
        found = []
        for k, v in m.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                found.append(("A1", f"{k} is {v}", "stop, lower LR by 2x, check AMP / inputs, resume from last good ckpt"))
        dr, df = m.get("d_real_mean"), m.get("d_fake_mean")
        if dr is not None and df is not None and dr - df > 0.85:
            found.append(("A2", f"D dominates (D(real)-D(fake)={dr - df:.2f})",
                          "raise DiffAugment p to 1.0, halve D LR, or add 0.1 label smoothing"))
        if dr is not None and df is not None and abs(dr - df) < 0.02 and epoch > 10:
            found.append(("A3", "D cannot separate real/fake", "check D receives the condition; G may be fine if val metrics rise"))
        if m.get("out_std_batch") is not None and m["out_std_batch"] < 0.02:
            found.append(("A4", "generator outputs nearly identical across batch (mode collapse)",
                          "resume from earlier ckpt, lower adv weight, check dropout and identity loss"))
        tr, va = m.get("train_rank1"), m.get("val_rank1")
        if tr is not None and va is not None and tr - va > 0.35:
            found.append(("A5", f"overfitting gap train-val rank1 = {tr - va:.2f}",
                          "keep the EMA best ckpt, stronger augmentation, stop early, freeze first encoder blocks"))
        self.history.append(m.get("val_rank1"))
        hv = [h for h in self.history if h is not None]
        if len(hv) >= 4 and hv[-1] < max(hv) - 0.10:
            found.append(("A6", f"val rank1 fell >10 pts from best {max(hv):.2f}",
                          "training past the optimum: early stopping should trigger, keep best ckpt"))
        if found:
            with open(self.path, "a") as fh:
                for code, msg, action in found:
                    fh.write(f"- epoch {epoch} [{code}] {msg}. Action: {action}\n")
        return found


def append_registry(registry_md, row):
    """row: dict with run_id, phase, best_epoch, val_rank1, val_rank3, notes."""
    p = Path(registry_md)
    if not p.exists():
        p.write_text("| run_id | phase | best_epoch | val_rank1 | val_rank3 | val_auc | notes |\n"
                     "|---|---|---|---|---|---|---|\n")
    with open(p, "a") as fh:
        fh.write("| {run_id} | {phase} | {best_epoch} | {val_rank1:.3f} | {val_rank3:.3f} | {val_auc:.3f} | {notes} |\n"
                 .format(**{"val_auc": float("nan"), "notes": "", **row}))
