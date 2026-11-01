"""
Reference training step and evaluation shared by GAN 1.0 (sketch -> photo) and GAN 2.0 (CCTV -> clean).
Tested end to end on CPU with synthetic data (see docs/model/shared/reference_material_tests.py and
docs/model/phase_2_gan_sketch/tests/test_train_loop_reference.py).

The real trainers (model/visagetrace/train/train_sketch.py, train_deocc.py) are thin wrappers around
these two functions: they build datasets, models, optimisers, then loop
    for epoch: train_one_epoch(...); if epoch % every == 0: evaluate(...) -> log, plot, checkpoint, early stop.

Batch dict contract (both GANs):
    cond      float (B, C_in, 256, 256) in [-1,1]   sketch (C_in=1) or GFPGAN-restored CCTV (C_in=3)
    target    float (B, 3, 256, 256) in [-1,1]      aligned ground-truth photo
    bank_idx  long  (B,)                            row of this identity in the train embedding bank
    occ_mask  float (B, 1, 256, 256) in {0,1}       GAN 2.0 only
"""

from dataclasses import dataclass

import numpy as np
import torch

from diffaug import diff_augment_pair
from losses import (bce_dice_loss, identity_loss, info_nce_bank, lsgan_d_loss, lsgan_g_loss, ramp,
                    weighted_l1)
from metrics import psnr, retrieval_metrics, seg_metrics, ssim, verification_metrics, verification_pairs
from train_utils import grad_norm


@dataclass
class LossCfg:
    w_adv: float = 1.0
    w_l1: float = 100.0
    l1_mask_weight: float = 1.0      # 5.0 for GAN 2.0
    w_vgg: float = 10.0
    w_id_max: float = 5.0
    id_ramp_start: int = 0
    id_ramp_end: int = 20
    w_nce: float = 1.0
    nce_tau: float = 0.07
    nce_start_epoch: int = 20
    w_mask: float = 0.0              # 1.0 for GAN 2.0
    diffaug_policy: str = "color,translation,cutout"
    diffaug_p: float = 0.8
    grad_clip: float = 10.0


def _split(out):
    return out if isinstance(out, tuple) else (out, None)


def train_one_epoch(epoch, G, D, loader, opt_g, opt_d, scaler, ema, cfg: LossCfg, logger, step,
                    device, vgg=None, embedder=None, bank=None, log_every=10, amp=True):
    """Returns the global step after the epoch. Logs step metrics every `log_every` steps."""
    G.train(); D.train()
    use_amp = amp and device.type == "cuda"
    w_id = ramp(epoch, cfg.id_ramp_start, cfg.id_ramp_end, cfg.w_id_max) if embedder is not None else 0.0
    w_nce = cfg.w_nce if (embedder is not None and bank is not None and epoch >= cfg.nce_start_epoch) else 0.0
    for batch in loader:
        cond = batch["cond"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        occ = batch.get("occ_mask")
        occ = occ.to(device) if occ is not None else None

        # ---- D step
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            fake, mask_logits = _split(G(cond))
            cr, tr = diff_augment_pair(cond, target, cfg.diffaug_policy, cfg.diffaug_p)
            cf, tf = diff_augment_pair(cond, fake.detach(), cfg.diffaug_policy, cfg.diffaug_p)
            d_real, d_fake = D(cr, tr), D(cf, tf)
            loss_d = lsgan_d_loss(d_real.float(), d_fake.float())
        opt_d.zero_grad(set_to_none=True)
        scaler.scale(loss_d).backward()
        scaler.unscale_(opt_d)
        gn_d = grad_norm(D)
        torch.nn.utils.clip_grad_norm_(D.parameters(), cfg.grad_clip)
        scaler.step(opt_d)

        # ---- G step
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            cf, tf = diff_augment_pair(cond, fake, cfg.diffaug_policy, cfg.diffaug_p)
            g_adv = lsgan_g_loss(D(cf, tf).float())
            wmap = None if occ is None else 1.0 + (cfg.l1_mask_weight - 1.0) * occ
            g_l1 = weighted_l1(fake.float(), target, wmap)
            g_vgg = vgg(fake.float(), target) if (vgg is not None and cfg.w_vgg > 0) else torch.zeros((), device=device)
        # Mask BCE+Dice computed in fp32: its gradients are small (~1% of L1) and underflow in fp16
        # under the AMP scale that is optimised for the dominant reconstruction loss.
        g_mask = (bce_dice_loss(mask_logits.float(), occ.float()) if (mask_logits is not None and occ is not None and cfg.w_mask > 0)
                  else torch.zeros((), device=device))
        g_id = torch.zeros((), device=device); g_nce = torch.zeros((), device=device)
        if w_id > 0 or w_nce > 0:
            e_fake = embedder(fake.float())
            with torch.no_grad():
                e_real = embedder(target)
            g_id = identity_loss(e_fake, e_real)
            if w_nce > 0:
                g_nce = info_nce_bank(e_fake, batch["bank_idx"].to(device), bank, cfg.nce_tau)
        loss_g = (cfg.w_adv * g_adv + cfg.w_l1 * g_l1 + cfg.w_vgg * g_vgg + w_id * g_id + w_nce * g_nce
                  + cfg.w_mask * g_mask)
        opt_g.zero_grad(set_to_none=True)
        scaler.scale(loss_g).backward()
        scaler.unscale_(opt_g)
        gn_g = grad_norm(G)
        torch.nn.utils.clip_grad_norm_(G.parameters(), cfg.grad_clip)
        scaler.step(opt_g)
        scaler.update()
        ema.update(G)

        step += 1
        if step % log_every == 0:
            logger.log_step(step, epoch=epoch, g_total=loss_g.item(), g_adv=g_adv.item(), g_l1=g_l1.item(),
                            g_vgg=g_vgg.item(), g_id=g_id.item(), g_nce=g_nce.item(), g_mask=g_mask.item(),
                            d_total=loss_d.item(), d_real=((d_real.detach().float() - 1) ** 2).mean().item(),
                            d_fake=(d_fake.detach().float() ** 2).mean().item(),
                            d_real_mean=d_real.detach().float().mean().item(), d_fake_mean=d_fake.detach().float().mean().item(),
                            grad_norm_g=gn_g, grad_norm_d=gn_d, w_id=w_id, w_nce=w_nce,
                            out_std_batch=fake.detach().float().std(dim=0).mean().item())
    return step


def to_uint8_bgr(t):
    """(B,3,H,W) in [-1,1] RGB-ordered tensor -> list of HxWx3 uint8 BGR arrays."""
    a = ((t.detach().float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [np.ascontiguousarray(x[:, :, ::-1]) for x in a]


@torch.no_grad()
def evaluate(G, probes, embed_fn, gallery_emb, gallery_ids, device, batch_size=8, cells=None,
             lpips_fn=None, threshold=None):
    """
    probes       list of dicts {"cond": (C,H,W) tensor, "target": (3,H,W) tensor, "identity": str, optional "occ_mask"}
    embed_fn     list of uint8 BGR canonical images -> (emb (N,512) normalised, raw norms (N,))  [ArcFace]
    gallery_*    ArcFace embeddings + ids of the gallery used for this split (val: train+val photos)
    cells        optional list of cell labels per probe ("mask/degraded") -> per-cell rank-1
    Returns (flat_metrics dict, payload dict for eval/epoch_XXXX.json, generated images list)
    """
    G.eval()
    gens, masks_p, masks_t, ssims, psnrs, lp = [], [], [], [], [], []
    for i in range(0, len(probes), batch_size):
        chunk = probes[i:i + batch_size]
        cond = torch.stack([p["cond"] for p in chunk]).to(device)
        tgt = torch.stack([p["target"] for p in chunk]).to(device)
        fake, mlog = _split(G(cond))
        fake = fake.float()
        ssims += ssim(fake, tgt).tolist(); psnrs += psnr(fake, tgt).tolist()
        if lpips_fn is not None:
            lp += lpips_fn(fake, tgt).flatten().tolist()
        if mlog is not None and "occ_mask" in chunk[0]:
            masks_p.append(torch.sigmoid(mlog.float()).cpu()); masks_t.append(torch.stack([p["occ_mask"] for p in chunk]))
        gens += to_uint8_bgr(fake)
    q_emb, q_norm = embed_fn(gens)
    tgt_emb, _ = embed_fn(to_uint8_bgr(torch.stack([p["target"] for p in probes])))
    q_ids = [p["identity"] for p in probes]
    ret = retrieval_metrics(q_emb, q_ids, gallery_emb, gallery_ids)
    s, l = verification_pairs(q_emb, q_ids, gallery_emb, gallery_ids)
    ver = verification_metrics(s, l, threshold=threshold)
    id_cos = (q_emb * tgt_emb).sum(axis=1)
    flat = {"rank1": ret["rank1"], "rank3": ret.get("rank3"), "rank5": ret.get("rank5"), "mrr": ret["mrr"],
            "id_cos": float(id_cos.mean()), "ssim": float(np.mean(ssims)), "psnr": float(np.mean(psnrs)),
            "lpips": float(np.mean(lp)) if lp else None, "auc": ver["auc"], "ap": ver["ap"], "eer": ver["eer"],
            "f1": ver["f1"], "precision": ver["precision"], "recall": ver["recall"], "accuracy": ver["accuracy"],
            "emb_norm": float(np.mean(q_norm))}
    payload = {"retrieval": ret, "verification": ver,
               "scores": {"genuine": s[l == 1].tolist(), "impostor": s[l == 0][:5000].tolist(),
                          "threshold": ver["threshold"]},
               "id_cos_per_probe": id_cos.tolist()}
    if masks_p:
        sm = seg_metrics(torch.cat(masks_p), torch.cat(masks_t))
        flat.update({f"mask_{k}": v for k, v in sm.items()})
        payload["mask"] = sm
    if cells is not None:
        first = np.array(ret["true_rank_per_query"])
        cells = np.array(cells)
        payload["per_cell_rank1"] = {c: float((first[cells == c] == 1).mean()) for c in np.unique(cells)}
    return flat, payload, gens
