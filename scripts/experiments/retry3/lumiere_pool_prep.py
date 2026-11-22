"""Pooled-cohort preparation (GPU host): LUMIERE visits re-encoded in MU's array orientation, with HD-GLIO labels.

LUMIERE's released atlas images are LAS; MU's are LPS. LUMIERE arrays are flipped along axis 1 (A -> P) before
cropping and encoding, so both cohorts share the same array layout for the encoder and the network.
Labels: HD-GLIO-AUTO FLAIR_origspace masks (released with LUMIERE), warped to the DBT atlas grid with DBT's
native->atlas rigid transform (the warp validated by the LUMIERE block-noise check), then flipped the same way.
whole = HD-GLIO 1|2, enh = HD-GLIO 2. DBT atlas whole masks are pooled too (blocks_dbt) for the placement check.
One crop box per patient (union of brain bounding boxes). MU caches are linked from main_v2 unchanged.
Writes caches and pairs.json to --out, and a patient-free placement summary to stdout.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from prep_retry3 import BOX, LU_SEQS, build_encoder, take

LPS = np.diag([-1., -1., 1.])


def read_tfm(path: Path):
    s = path.read_text()
    P = [float(x) for x in re.search(r"\nParameters: (.*)", s)[1].split()]
    Fx = [float(x) for x in re.search(r"FixedParameters: (.*)", s)[1].split()]
    return np.array(P[:9]).reshape(3, 3), np.array(P[9:]), np.array(Fx)


def warp(M, Maff, A, t, c, atlas_aff, atlas_shape):
    """Nearest-neighbour reverse map of each atlas voxel to the native mask (same as the audit's extract.py)."""
    out = np.zeros(atlas_shape, np.int8)
    Ainv = np.linalg.inv(A); inv_aff = np.linalg.inv(Maff)
    jj, kk = np.meshgrid(np.arange(atlas_shape[1]), np.arange(atlas_shape[2]), indexing="ij")
    jk = np.stack([jj.ravel(), kk.ravel()], 1).astype(float)
    for i0 in range(0, atlas_shape[0], 16):
        ii = np.arange(i0, min(i0 + 16, atlas_shape[0]))
        g = np.concatenate([np.concatenate([np.full((len(jk), 1), i), jk], 1) for i in ii])
        lps = nib.affines.apply_affine(atlas_aff, g) @ LPS.T
        nat = ((Ainv @ (lps - c - t).T).T + c) @ LPS.T
        v = np.rint(nib.affines.apply_affine(inv_aff, nat)).astype(int)
        ok = ((v >= 0) & (v < np.array(M.shape))).all(1)
        vals = np.zeros(len(g), np.int8); vals[ok] = M[v[ok, 0], v[ok, 1], v[ok, 2]]
        out[ii[0]:ii[-1] + 1] = vals.reshape(len(ii), atlas_shape[1], atlas_shape[2])
    return out


def pool8(m):
    return F.avg_pool3d(torch.from_numpy(m.astype(np.float32))[None, None], 8)[0, 0].numpy()


@torch.no_grad()
def encode(enc, imgs, lo):
    brain = np.any([i > 0 for i in imgs], axis=0)
    x = []
    for i in imgs:
        v = i[brain]
        x.append(take(np.where(brain, (i - v.mean()) / max(v.std(), 1e-6), 0.0).astype(np.float32), lo))
    x = torch.from_numpy(np.stack(x))[None].cuda()
    h = enc.stem(x)
    for k in range(4):
        h = enc.stages[k](h)
    return {"s3": h[0].half().cpu().numpy(), "s4": enc.stages[4](h)[0].half().cpu().numpy(),
            "img4": F.avg_pool3d(x, 4)[0].half().cpu().numpy(), "crop_lo": lo}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lumiere", type=Path, required=True, help="lumiere_atlas/Imaging")
    ap.add_argument("--mu-work", type=Path, required=True, help="main_v2 (MU caches and pairs.json)")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cache = a.out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    pairs = json.loads((a.mu_work / "pairs.json").read_text())
    mu = [p for p in pairs if p["cohort"] == "mu"]
    lu = [p for p in pairs if p["cohort"] == "lumiere"]
    if a.limit:
        lu = [p for p in lu if p["patient"] in sorted({q["patient"] for q in lu})[: a.limit]]
    for p in mu:
        for v in p["visits"]:
            dst = cache / f"mu__{p['patient']}__{v}.npz"
            if not dst.exists():
                dst.symlink_to(a.mu_work / "cache" / dst.name)
    visits = sorted({(p["patient"], v) for p in lu for v in p["visits"]})
    enc = build_encoder(a.ckpt).cuda()
    def load(pid, v):
        d = a.lumiere / pid / v
        ss = d / "DeepBraTumIA-segmentation" / "atlas" / "skull_strip"
        imgs = [np.asarray(nib.load(str(ss / f"{s}_skull_strip.nii.gz")).dataobj, dtype=np.float32)[:, ::-1, :].copy() for s in LU_SEQS]
        return d, imgs
    ext = {}
    for pid, v in visits:  # pass 1: per-patient box from brain extents
        _, imgs = load(pid, v)
        idx = np.argwhere(np.any([i > 0 for i in imgs], axis=0))
        e = ext.get(pid); ext[pid] = (idx.min(0), idx.max(0)) if e is None else (np.minimum(e[0], idx.min(0)), np.maximum(e[1], idx.max(0)))
    boxes = {pid: (((e[0] + e[1]) / 2).round().astype(int) - BOX // 2) for pid, e in ext.items()}
    inside, dices = [], []
    for n, (pid, v) in enumerate(visits):  # pass 2: labels, encoding
        d, imgs = load(pid, v)
        seg = nib.load(str(d / "DeepBraTumIA-segmentation" / "atlas" / "segmentation" / "seg_mask.nii.gz"))
        h = nib.load(str(d / "HD-GLIO-AUTO-segmentation" / "native" / "segmentation_FLAIR_origspace.nii.gz"))
        A, t, c = read_tfm(d / "DeepBraTumIA-segmentation" / "native" / "transformation" / "flair.tfm")
        hw = warp(np.asarray(h.dataobj).round().astype(np.int8), h.affine, A, t, c, seg.affine, seg.shape)[:, ::-1, :].copy()
        dbt = (np.asarray(seg.dataobj) > 0)[:, ::-1, :].copy()
        lo = boxes[pid]
        rec = encode(enc, imgs, lo)
        brain = take(np.any([i > 0 for i in imgs], axis=0), lo)
        hw_c, dbt_c = take(hw, lo), take(dbt, lo)
        whole = hw_c > 0
        rec["blocks_whole"] = pool8(whole).astype(np.float16)
        rec["blocks_enh"] = pool8(hw_c == 2).astype(np.float16)
        rec["blocks_dbt"] = pool8(dbt_c).astype(np.float16)
        np.savez(cache / f"lumiere__{pid}__{v}.npz", **rec)
        if whole.sum():
            inside.append(float((whole & brain).sum() / whole.sum()))
        bh, bd = rec["blocks_whole"] >= 0.1, rec["blocks_dbt"] >= 0.1
        if bh.sum() + bd.sum():
            dices.append(float(2 * (bh & bd).sum() / (bh.sum() + bd.sum())))
        if n % 100 == 0:
            print(f"{n}/{len(visits)}", flush=True)
    for p in lu:
        p["actions"] = None; p["actions_known"] = False
        p.setdefault("day_current", None)
    (a.out / "pairs.json").write_text(json.dumps(mu + lu, indent=1))
    print(json.dumps({"mu_pairs": len(mu), "lumiere_pairs": len(lu), "lumiere_visits": len(visits),
                      "placement_hdg_inside_brain_median": float(np.median(inside)), "placement_hdg_inside_brain_p05": float(np.quantile(inside, 0.05)),
                      "block_dice_hdg_vs_dbt_median": float(np.median(dices)), "block_dice_p10": float(np.quantile(dices, 0.1)),
                      "visits_with_hdg_abnormality": len(inside)}, indent=1))


if __name__ == "__main__":
    main()
