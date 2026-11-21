"""Retry 3 positive control (GPU host): synthetic pairs with a learnable image cue.

For each MU current visit: plant a faint spherical hyperintensity (+0.5 SD, Gaussian profile,
diameter 6-10 mm) in T2 and FLAIR, centred 8-16 mm outside the whole abnormality along a random
direction and inside the brain. The synthetic next scan raises the same region by +2.0 SD and
adds it to the whole-abnormality mask. Caches use the same format as prep_retry3.py; pairs get
cohort "syn" with actions unknown. Brief: docs/retry-3-jepa-world-model/BRIEF.md (positive control).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from prep_retry3 import MU_SEQS, build_encoder, crop_box, take

SAVE_X = True


@torch.no_grad()
def encode(enc, x: np.ndarray, whole: np.ndarray, enh: np.ndarray, out: Path, lo):
    t = torch.from_numpy(x)[None].cuda()
    h = enc.stem(t)
    for k in range(4):
        h = enc.stages[k](h)
    s4 = enc.stages[4](h)
    w = torch.from_numpy(whole.astype(np.float32))[None, None]
    e = torch.from_numpy(enh.astype(np.float32))[None, None]
    np.savez(out, s3=h[0].half().cpu().numpy(), s4=s4[0].half().cpu().numpy(),
             img4=F.avg_pool3d(t, 4)[0].half().cpu().numpy(), crop_lo=lo,
             blocks_whole=F.avg_pool3d(w, 8)[0, 0].half().numpy(), blocks_enh=F.avg_pool3d(e, 8)[0, 0].half().numpy())
    if SAVE_X:
        np.save(str(out).replace(".npz", ".x.npy"), x.astype(np.float16))  # full-res input (amendment 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu-images", type=Path, required=True)
    ap.add_argument("--mu-pairs", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dose", type=float, default=0.5, help="current-scan cue in SD (amendment 9)")
    ap.add_argument("--next-dose", type=float, default=2.5)
    ap.add_argument("--uniform", action="store_true", help="amendment 9: uniform placement over the 1-24 mm band")
    ap.add_argument("--no-x", action="store_true", help="do not save full-resolution inputs")
    a = ap.parse_args()
    global SAVE_X
    SAVE_X = not a.no_x
    cache = a.out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    enc = build_encoder(a.ckpt).cuda()
    rng = np.random.default_rng(20261122)
    visits = sorted({(r["patient"], r["visits"][0]) for r in json.loads(a.mu_pairs.read_text())})
    if a.limit:
        visits = visits[: a.limit]
    pairs, skipped = [], 0
    for pid, v in visits:
        d = a.mu_images / pid / v; stem = f"{pid}_{v}"
        imgs = [np.asarray(nib.load(str(d / f"{stem}_brain_{s}.nii.gz")).dataobj, dtype=np.float32) for s in MU_SEQS]
        mask = np.asarray(nib.load(str(d / f"{stem}_tumorMask.nii.gz")).dataobj).astype(np.int16)
        brain = np.any([i > 0 for i in imgs], axis=0)
        lo = crop_box(brain)
        z = np.stack([take(np.where(brain, (i - i[brain].mean()) / max(i[brain].std(), 1e-6), 0), lo) for i in imgs]).astype(np.float32)
        m = take(mask, lo); br = take(brain.astype(np.uint8), lo).astype(bool)
        whole = np.isin(m, (1, 2, 3))
        if not whole.any():
            skipped += 1; continue
        dist = ndimage.distance_transform_edt(~whole)
        inner = ndimage.binary_erosion(br, iterations=6)
        centre = np.argwhere(whole).mean(0)
        placed = None
        if a.uniform:  # amendment 9: uniform over brain voxels outside the lesion, 1-24 mm away
            cand = np.argwhere((dist >= 1) & (dist <= 24) & inner & ~whole)
            if len(cand):
                placed = cand[rng.integers(len(cand))]
        else:
            for _ in range(200):
                u = rng.normal(size=3); u /= np.linalg.norm(u)
                for r in np.arange(1, 120):
                    p = np.round(centre + r * u).astype(int)
                    if np.any(p < 0) or np.any(p >= z.shape[1:]):
                        break
                    if 8 <= dist[tuple(p)] <= 16 and inner[tuple(p)]:
                        placed = p; break
                if placed is not None:
                    break
        if placed is None:
            skipped += 1; continue
        radius = rng.uniform(3, 5)
        grid = np.indices(z.shape[1:]).astype(np.float32)
        d2 = sum((grid[i] - placed[i]) ** 2 for i in range(3))
        profile = np.exp(-d2 / (2 * radius ** 2)) * (d2 <= (2 * radius) ** 2) * br
        blob = d2 <= radius ** 2
        cur, nxt = z.copy(), z.copy()
        for ch in (2, 3):  # t2w, t2f
            cur[ch] += a.dose * profile
            nxt[ch] += a.next_dose * profile
        k_cur, k_next = f"syn__{pid}__{v}-cur", f"syn__{pid}__{v}-next"
        encode(enc, cur, whole, m == 3, cache / f"{k_cur}.npz", lo)
        encode(enc, nxt, whole | blob, m == 3, cache / f"{k_next}.npz", lo)
        np.savez_compressed(cache / f"{k_next}-planted.npz", planted_blocks=F.avg_pool3d(
            torch.from_numpy(blob.astype(np.float32))[None, None], 8)[0, 0].numpy())
        pairs.append({"cohort": "syn", "patient": pid, "visits": [f"{v}-cur", f"{v}-next"], "horizon": 90,
                      "day_current": 180, "actions": None})
    (a.out / "pairs_syn.json").write_text(json.dumps(pairs, indent=1))
    print(json.dumps({"synthetic_pairs": len(pairs), "skipped": skipped}))


if __name__ == "__main__":
    main()
