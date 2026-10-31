"""
Check that every config, material file, contract and key document agrees with docs/project_spec.yaml.

    python docs/master_phase_0/tests/check_spec_consistency.py            # docs only (works before the repo exists)
    python docs/master_phase_0/tests/check_spec_consistency.py --repo .   # also the code in model/, backend/, frontend/, database/

Only needs PyYAML. Python sources are read with `ast` (nothing is imported), so no torch is required.
Exit code 0 = PASS. Fix the file the failing line names, or change the spec first and log it in DECISIONS.md.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

import yaml

DOCS = Path(__file__).resolve().parents[2]
results = []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name:62s} {info}")


def eq(name, got, want):
    ok = got == want if not isinstance(want, float) else (got is not None and abs(float(got) - want) < 1e-12)
    check(name, ok, "" if ok else f"got {got!r}, spec {want!r}")


# ------------------------------------------------------------------ AST helpers

def _defs(files):
    for f in files:
        try:
            tree = ast.parse(Path(f).read_text())
        except (SyntaxError, UnicodeDecodeError):
            continue
        yield f, tree


def func_defaults(files, name, cls=None):
    """Defaults of def `name` (optionally inside class `cls`) found in any of `files`."""
    for f, tree in _defs(files):
        for node in ast.walk(tree):
            if cls and isinstance(node, ast.ClassDef) and node.name == cls:
                scope = node.body
            elif not cls and isinstance(node, ast.Module):
                scope = node.body
            else:
                continue
            for fn in scope:
                if isinstance(fn, ast.FunctionDef) and fn.name == name:
                    args = fn.args.args[-len(fn.args.defaults):] if fn.args.defaults else []
                    out = {}
                    for a, d in zip(args, fn.args.defaults):
                        try:
                            out[a.arg] = ast.literal_eval(d)
                        except ValueError:
                            pass
                    return out, f
    return None, None


def dataclass_defaults(files, cls):
    for f, tree in _defs(files):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls:
                out = {}
                for st in node.body:
                    if isinstance(st, ast.AnnAssign) and st.value is not None:
                        try:
                            out[st.target.id] = ast.literal_eval(st.value)
                        except ValueError:
                            pass
                return out, f
    return None, None


def module_constants(path):
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def text(path):
    return Path(path).read_text() if Path(path).exists() else ""


# ------------------------------------------------------------------ checks

def check_configs(S, sketch_cfg, cctv_cfg, label):
    g = yaml.safe_load(text(sketch_cfg)) if Path(sketch_cfg).exists() else None
    check(f"[{label}] gan_sketch.yaml present", g is not None, str(sketch_cfg))
    if g:
        m, L, ft, pt, ev = S["models"]["gan1"], S["training"]["gan1_loss"], S["training"]["gan1_finetune"], S["training"]["gan1_pretrain"], g["eval"]
        for k in ("in_ch", "out_ch", "nf", "depth", "attn_res", "dropout"):
            eq(f"[{label}] gan_sketch model.{k}", g["model"][k], m[k])
        for k, v in L.items():
            eq(f"[{label}] gan_sketch loss.{k}", g["loss"][k], v)
        eq(f"[{label}] gan_sketch diffaug.p", g["diffaug"]["p"], S["training"]["diffaug"]["p"])
        eq(f"[{label}] gan_sketch diffaug.policy", g["diffaug"]["policy"], S["training"]["diffaug"]["policy"])
        for k in ("epochs", "batch_size", "lr_g", "lr_d", "lr_decay_start", "ema_decay", "grad_clip", "amp"):
            eq(f"[{label}] gan_sketch finetune.{k}", g["finetune"][k], ft[k])
        eq(f"[{label}] gan_sketch finetune.betas", list(g["finetune"]["betas"]), ft["betas"])
        for k in ("epochs", "batch_size", "lr"):
            eq(f"[{label}] gan_sketch pretrain.{k}", g["pretrain"][k], pt[k])
        eq(f"[{label}] gan_sketch eval.every_epochs", ev["every_epochs"], ft["eval_every"])
        eq(f"[{label}] gan_sketch eval.early_stop_patience", ev["early_stop_patience"], ft["early_stop_patience"])
        eq(f"[{label}] gan_sketch eval.sample_ids", ev["sample_ids"], ft["sample_ids"])
        eq(f"[{label}] gan_sketch eval.train_probe_ids", ev["train_probe_ids"], S["data"]["train_probe_ids"])
        eq(f"[{label}] gan_sketch seed", g["seed"], S["training"]["seed"])
        eq(f"[{label}] gan_sketch image_size", g["data"]["image_size"], S["data"]["canonical_size"])
    c = yaml.safe_load(text(cctv_cfg)) if Path(cctv_cfg).exists() else None
    check(f"[{label}] gan_cctv.yaml present", c is not None, str(cctv_cfg))
    if c:
        L, T = S["training"]["gan2_loss"], S["training"]["gan2_train"]
        for k, v in L.items():
            eq(f"[{label}] gan_cctv loss.{k}", c["loss"][k], v)
        for k in ("epochs", "batch_size", "lr_g", "lr_d", "lr_decay_start", "weak_cell_boost", "hard_id_weight"):
            eq(f"[{label}] gan_cctv train.{k}", c["train"][k], T[k])
        eq(f"[{label}] gan_cctv eval.every_epochs", c["eval"]["every_epochs"], T["eval_every"])
        eq(f"[{label}] gan_cctv eval.early_stop_patience", c["eval"]["early_stop_patience"], T["early_stop_patience"])
        eq(f"[{label}] gan_cctv eval.sample_ids", c["eval"]["sample_ids"], T["sample_ids"])
        eq(f"[{label}] gan_cctv align_jitter_px", c["data"]["align_jitter_px"], S["cctv"]["train_align_jitter"]["px"])
        eq(f"[{label}] gan_cctv align_jitter_deg", c["data"]["align_jitter_deg"], S["cctv"]["train_align_jitter"]["deg"])
        eq(f"[{label}] gan_cctv diffaug.p", c["diffaug"]["p"], S["training"]["diffaug"]["p"])
        eq(f"[{label}] gan_cctv model.mask_nf", c["model"]["mask_nf"], S["models"]["gan2"]["mask_nf"])
        eq(f"[{label}] gan_cctv model.nf", c["model"]["nf"], S["models"]["gan2"]["nf"])


def check_python(S, files, label):
    d, f = dataclass_defaults(files, "LossCfg")
    check(f"[{label}] LossCfg found", d is not None)
    if d:
        L = S["training"]["gan1_loss"]
        for k in ("w_adv", "w_l1", "w_vgg", "w_id_max", "id_ramp_start", "id_ramp_end", "w_nce", "nce_tau", "nce_start_epoch"):
            eq(f"[{label}] LossCfg.{k} (GAN 1.0 defaults)", d[k], L[k])
        eq(f"[{label}] LossCfg.diffaug_p", d["diffaug_p"], S["training"]["diffaug"]["p"])
        eq(f"[{label}] LossCfg.grad_clip", d["grad_clip"], S["training"]["gan1_finetune"]["grad_clip"])
    d, _ = func_defaults(files, "__init__", "UNetAttn")
    if d is not None:
        m = S["models"]["gan1"]
        for k in ("nf", "depth", "attn_res", "dropout"):
            eq(f"[{label}] UNetAttn default {k}", d[k], m[k])
    else:
        check(f"[{label}] UNetAttn found", False)
    d, _ = func_defaults(files, "__init__", "DeoccNet")
    if d is not None:
        m = S["models"]["gan2"]
        eq(f"[{label}] DeoccNet nf", d["nf"], m["nf"]); eq(f"[{label}] DeoccNet mask_nf", d["mask_nf"], m["mask_nf"])
        eq(f"[{label}] DeoccNet depth", d["depth"], m["gen_depth"]); eq(f"[{label}] DeoccNet mask_depth", d["mask_depth"], m["mask_net_depth"])
    else:
        check(f"[{label}] DeoccNet found", False)
    d, _ = func_defaults(files, "__init__", "GateFusion")
    if d is not None:
        F = S["models"]["fusion_gate"]
        eq(f"[{label}] GateFusion hidden", d["hidden"], F["hidden"]); eq(f"[{label}] GateFusion dropout", d["dropout"], F["dropout"])
        eq(f"[{label}] GateFusion modality_dropout", d["modality_dropout"], F["modality_dropout"])
    else:
        check(f"[{label}] GateFusion found", False)
    d, _ = func_defaults(files, "fit_temperature")
    if d is not None:
        eq(f"[{label}] fit_temperature t_min", d["t_min"], S["training"]["calibration"]["t_min"])
        eq(f"[{label}] fit_temperature t_max", d["t_max"], S["training"]["calibration"]["t_max"])
    else:
        check(f"[{label}] fit_temperature found", False)
    d, _ = func_defaults(files, "rocchio_rerank")
    if d is not None:
        eq(f"[{label}] rocchio beta", d["beta"], S["serving"]["rocchio"]["beta"])
        eq(f"[{label}] rocchio gamma", d["gamma"], S["serving"]["rocchio"]["gamma"])
    d, _ = func_defaults(files, "__init__", "Restorer")
    if d is not None:
        eq(f"[{label}] GFPGAN weight", d["weight"], S["cctv"]["gfpgan_weight"])
    src = "\n".join(text(f) for f in files)
    A = S["training"]["anomaly"]
    for nm, pat in (("d_gap", r"dr - df > ([0-9.]+)"), ("train_val_gap", r"tr - va > ([0-9.]+)"),
                    ("val_drop", r"max\(hv\) - ([0-9.]+)"), ("out_std_min", r'out_std_batch"\] < ([0-9.]+)')):
        mm = re.search(pat, src)
        eq(f"[{label}] AnomalyMonitor {nm}", float(mm.group(1)) if mm else None, A[nm])
    for nm, d in (("EMB_DIM", S["models"]["embed_dim"]), ("Q_DIM", S["models"]["quality_dim"])):
        mm = re.search(rf"^{nm} = (\d+)", src, re.M)
        eq(f"[{label}] fusion {nm}", int(mm.group(1)) if mm else None, d)


def check_cctv_generator(S, path, label):
    s = text(path)
    check(f"[{label}] CCTV generator present", bool(s), str(path))
    if not s:
        return
    C = module_constants(path)
    eq(f"[{label}] CCTV occlusions", C.get("OCCLUSIONS"), S["cctv"]["occlusions"])
    eq(f"[{label}] CCTV qualities", C.get("QUALITIES"), S["cctv"]["qualities"])
    sp = S["data"]["splits"]
    mm = re.search(r"n_train, n_val = (\d+), (\d+)", s)
    eq(f"[{label}] CCTV make_splits sizes", (int(mm.group(1)), int(mm.group(2))) if mm else None, (sp["train"], sp["val"]))
    pairs = {
        "face_px_degraded": (r"target_face = rng\.uniform\(([0-9.]+), ([0-9.]+)\)", S["cctv"]["face_px_degraded"]),
        "yaw_deg": (r"yaw = rng\.uniform\(-([0-9.]+), ([0-9.]+)\)", [S["cctv"]["yaw_deg"]] * 2),
        "roll_deg": (r"roll = rng\.uniform\(-([0-9.]+), ([0-9.]+)\)", [S["cctv"]["roll_deg"]] * 2),
        "gaussian_blur_sigma": (r"s = rng\.uniform\(([0-9.]+), ([0-9.]+)\)", S["cctv"]["gaussian_blur_sigma"]),
        "noise_sigma": (r"sigma = rng\.uniform\(([0-9.]+), ([0-9.]+)\)", S["cctv"]["noise_sigma"]),
        "lowlight_gamma": (r"gm = rng\.uniform\(([0-9.]+), ([0-9.]+)\)", S["cctv"]["lowlight_gamma"]),
    }
    for nm, (pat, want) in pairs.items():
        mm = re.search(pat, s)
        got = [float(mm.group(1)), float(mm.group(2))] if mm else None
        eq(f"[{label}] CCTV {nm}", got, [float(x) for x in want])
    mm = re.search(r"q = rng\.randrange\((\d+), (\d+)\)", s)
    eq(f"[{label}] CCTV jpeg_quality", [int(mm.group(1)), int(mm.group(2)) - 1] if mm else None, S["cctv"]["jpeg_quality"])
    mm = re.search(r"L, ang = rng\.randrange\((\d+), (\d+), 2\)", s)
    eq(f"[{label}] CCTV motion_blur_px", [int(mm.group(1)), int(mm.group(2)) - 1] if mm else None, S["cctv"]["motion_blur_px"])
    mm = re.search(r'"--variants-train", type=int, default=(\d+)', s)
    eq(f"[{label}] CCTV variants_train", int(mm.group(1)) if mm else None, S["cctv"]["variants_train"])
    mm = re.search(r'"--variants-eval", type=int, default=(\d+)', s)
    eq(f"[{label}] CCTV variants_eval", int(mm.group(1)) if mm else None, S["cctv"]["variants_eval"])
    sp = S["data"]["splits"]; c = S["cctv"]
    total = sp["train"] * c["cells"] * c["variants_train"] + (sp["val"] + sp["test"]) * c["cells"] * c["variants_eval"]
    eq("[spec] CCTV total_images arithmetic", total, c["total_images"])


def check_contracts(S, interface, schema_sql, types_ts, label):
    C = module_constants(interface) if Path(interface).exists() else {}
    check(f"[{label}] model interface present", bool(C), str(interface))
    if C:
        eq(f"[{label}] interface EMBED_DIM", C.get("EMBED_DIM"), S["models"]["embed_dim"])
        eq(f"[{label}] interface STAGE_KEYS", [k for k, _ in C.get("STAGE_KEYS", [])], S["serving"]["stage_keys"])
        eq(f"[{label}] interface FUSION_METHODS", C.get("FUSION_METHODS"), S["serving"]["fusion_methods_in"])
        eq(f"[{label}] interface REGIONS", C.get("REGIONS"), S["serving"]["regions"])
        eq(f"[{label}] interface MODEL_VERSION_MOCK", C.get("MODEL_VERSION_MOCK"), S["serving"]["mock"]["model_version"])
    sql = text(schema_sql)
    dims = set(re.findall(r"vector\((\d+)\)", sql))
    eq(f"[{label}] SQL vector dims", dims, {str(S["models"]["embed_dim"])})
    mm = re.search(r"temperature\s+REAL NOT NULL DEFAULT ([0-9.]+)", sql)
    eq(f"[{label}] SQL default temperature", float(mm.group(1)) if mm else None, S["serving"]["mock"]["temperature"])
    mm = re.search(r"threshold\s+REAL NOT NULL DEFAULT ([0-9.]+)", sql)
    eq(f"[{label}] SQL default threshold", float(mm.group(1)) if mm else None, S["serving"]["mock"]["threshold"])
    ts = text(types_ts)
    mm = re.search(r"STAGE_ORDER: StageKey\[\] = \[(.*?)\];", ts, re.S)
    got = re.findall(r'"([a-z_]+)"', mm.group(1)) if mm else None
    eq(f"[{label}] TS STAGE_ORDER", got, S["serving"]["stage_keys"])
    mm = re.search(r"REGIONS = \[(.*?)\]", ts)
    eq(f"[{label}] TS REGIONS", re.findall(r'"([a-z]+)"', mm.group(1)) if mm else None, S["serving"]["regions"])


def check_docs_text(S):
    claude = text(DOCS / "master_phase_0/material/required_files/CLAUDE.md")
    spec = text(DOCS / "PROJECT_SPEC.md")
    sp = S["data"]["splits"]
    tokens = {
        "split": f"{sp['train']} train / {sp['val']} val / {sp['test']} test",
        "cctv total": f"{S['cctv']['total_images']:,}",
        "gan1 params": f"{S['models']['gan1']['params_m']} M",
        "gan2 params": f"{S['models']['gan2']['params_m']} M",
        "gate params": f"{S['models']['fusion_gate']['params']:,}",
        "diffaug": f"DiffAugment p {S['training']['diffaug']['p']}",
        "ema": f"EMA {S['training']['gan1_finetune']['ema_decay']}",
        "tau": f"tau {S['training']['gan1_loss']['nce_tau']}",
        "modality dropout": f"modality dropout {S['models']['fusion_gate']['modality_dropout']}",
        "ship rule": f"{S['training']['fusion']['ship_gate_margin_queries']} of {S['training']['fusion']['val_queries']}",
        "T bounds": f"{S['training']['calibration']['t_min']}-{S['training']['calibration']['t_max']}",
        "gan1 batch/lr": "batch 4, lr 1e-4",
        "gan2 batch/lr": "batch 8 (one per cell), lr 2e-4",
        "patience": f"{S['training']['gan1_finetune']['early_stop_patience']} (GAN 1.0) / {S['training']['gan2_train']['early_stop_patience']} (GAN 2.0)",
        "gap": f"gap < {S['acceptance']['max_train_val_gap']}",
        "mask iou": f"mask IoU >= {S['acceptance']['mask_iou_min']:.2f}",
    }
    for nm, tok in tokens.items():
        check(f"[docs] CLAUDE.md states {nm}", tok in claude, "" if tok in claude else f"missing '{tok}'")
    spec_tokens = {
        "split": f"train {sp['train']}, validation {sp['val']}, test {sp['test']}",
        "cctv total": f"{S['cctv']['total_images']:,} images",
        "gate params": f"{S['models']['fusion_gate']['params']:,} params",
        "ship rule": f"at least {S['training']['fusion']['ship_gate_margin_queries']} of the {S['training']['fusion']['val_queries']} queries",
        "face px": f"{S['cctv']['face_px_degraded'][0]}-{S['cctv']['face_px_degraded'][1]} px",
        "T bounds": f"[{S['training']['calibration']['t_min']}, {S['training']['calibration']['t_max']}]",
        "tables": "12 tables",
    }
    for nm, tok in spec_tokens.items():
        check(f"[docs] PROJECT_SPEC.md states {nm}", tok in spec, "" if tok in spec else f"missing '{tok}'")
    forbidden = ["10 to 15 epochs", "10-15 epochs", "2 validation people", "80/10/10 split", "54 M param", "28 to 56"]
    for p in DOCS.rglob("*.md"):
        t = p.read_text()
        for f in forbidden:
            if re.search(r"(?<![0-9])" + re.escape(f), t):
                check(f"[docs] no stale phrase '{f}'", False, str(p.relative_to(DOCS)))
    for p in [DOCS / "master_phase_0/context/00_project_overview.md", DOCS / "preface.md", DOCS / "model/shared/training_protocol.md"]:
        t = text(p)
        ok = all(str(n) in t for n in (sp["train"], sp["val"], sp["test"]))
        check(f"[docs] split numbers in {p.relative_to(DOCS)}", ok)
    prog = text(DOCS / "status/PROGRESS.md")
    ids_prog = set(re.findall(r"^\| ([A-Z]{1,2}\d\.\d) ", prog, re.M))
    ids_lib = set()
    for p in DOCS.rglob("prompt_library.md"):
        ids_lib |= set(re.findall(r"^## ([A-Z]{1,2}\d\.\d)\b", p.read_text(), re.M))
    check("[docs] every prompt id is on the PROGRESS board", ids_lib <= ids_prog, f"missing {sorted(ids_lib - ids_prog)}" if ids_lib - ids_prog else f"{len(ids_lib)} prompts")
    check("[docs] every PROGRESS id has a prompt", ids_prog <= ids_lib, f"orphans {sorted(ids_prog - ids_lib)}" if ids_prog - ids_lib else "")
    env = text(DOCS / "master_phase_0/material/required_files/env.example")
    eq("[docs] env POSTGRES_PORT", (re.search(r"POSTGRES_PORT=(\d+)", env) or [None, None])[1], str(S["serving"]["ports"]["postgres"]))
    check("[docs] env CORS frontend port", f"localhost:{S['serving']['ports']['frontend']}" in env)
    check("[docs] CLAUDE.md ports", all(str(v) in claude for v in S["serving"]["ports"].values()))
    rs = text(DOCS / "frontend/phase_1_investigate_flow/material/revealSchedule.ts")
    mm = re.search(r"maxTotal: (\d+)", rs)
    eq("[docs] reveal maxTotal", int(mm.group(1)) if mm else None, S["serving"]["reveal_max_ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None, help="repo root: also check the code copied into model/, frontend/, database/")
    a = ap.parse_args()
    S = yaml.safe_load((DOCS / "project_spec.yaml").read_text())
    print(f"spec version {S['version']}\n")

    mat = sorted(str(p) for p in DOCS.rglob("material/*.py"))
    check_configs(S, DOCS / "model/phase_2_gan_sketch/material/gan_sketch.yaml",
                  DOCS / "model/phase_3_gan_cctv/material/gan_cctv.yaml", "docs")
    check_python(S, mat, "docs")
    check_cctv_generator(S, DOCS / "model/phase_1_data/material/make_cctv.py", "docs")
    C = DOCS / "master_phase_0/material/contracts"
    check_contracts(S, C / "model_interface.py", C / "db_schema.sql", C / "api_types.ts", "docs")
    check_docs_text(S)

    if a.repo:
        R = Path(a.repo).resolve()
        code = sorted(str(p) for p in (R / "model/visagetrace").rglob("*.py")) + \
            sorted(str(p) for p in (R / "backend/app").rglob("*.py"))
        check_configs(S, R / "model/configs/gan_sketch.yaml", R / "model/configs/gan_cctv.yaml", "repo")
        check_python(S, code, "repo")
        check_cctv_generator(S, R / "model/visagetrace/data/cctv_synth.py", "repo")
        check_contracts(S, R / "model/visagetrace/interface.py", R / "database/migrations/001_init.sql",
                        R / "frontend/src/api/types.ts", "repo")

    n = sum(results)
    print(f"\nRESULT: {'PASS' if all(results) else 'FAIL'} ({n}/{len(results)})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
