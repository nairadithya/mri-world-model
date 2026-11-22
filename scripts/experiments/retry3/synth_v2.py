"""Retry 3 control v2 (amendment 12, GPU host): synthetic pairs that require transport and gating.

For each MU current visit: plant a cue (Gaussian, diameter 6-10 mm, +dose SD in T2 and FLAIR)
1-8 mm outside the whole abnormality. Its target point lies 16 mm further along the outward direction
(cue minus lesion centroid) and must be inside the brain, outside the lesion and <= 24 mm from it,
so the target falls inside the scored candidate band.
  action variant: action ~ Bernoulli(0.5). Action 1: the next scan keeps the cue and gains a lesion
    (+2.5 SD, diameter 12-16 mm) at the target, added to the whole-abnormality mask. Action 0: the cue fades
    and nothing appears. The action is given through the "new_treatment" slot with actions known.
  no-action variant: the lesion always appears at the target; actions are unknown.
Same cache format as prep_retry3.py; *-planted.npz holds the TARGET blocks. Brief: amendment 12.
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

import synth_retry3
from prep_retry3 import MU_SEQS, build_encoder, crop_box, take

ACTION_KEYS = ("rt_frac", "rt_recent", "tmz_frac", "bev_frac", "other_systemic_frac", "ttf_frac",
               "local_procedure", "new_treatment", "log_days_since_rt_end")


def sphere(shape, centre, radius, brain):
    grid = np.indices(shape).astype(np.float32)
    d2 = sum((grid[i] - centre[i]) ** 2 for i in range(3))
    return np.exp(-d2 / (2 * radius ** 2)) * (d2 <= (2 * radius) ** 2) * brain, d2 <= radius ** 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu-images", type=Path, required=True)
    ap.add_argument("--mu-pairs", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dose", type=float, default=2.0)
    ap.add_argument("--variant", choices=("action", "noaction"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--placements", type=int, default=1, help="amendment 14b: cue placements per current visit")
    a = ap.parse_args()
    synth_retry3.SAVE_X = False
    cache = a.out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    enc = build_encoder(a.ckpt).cuda()
    rng = np.random.default_rng(20261123 + int(a.dose * 10) + (0 if a.variant == "action" else 7) + (0 if a.placements == 1 else 1400))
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
        centroid = np.argwhere(whole).mean(0)
        cand = np.argwhere((dist >= 1) & (dist <= 8) & inner & ~whole)
        for k in range(a.placements):
            rng.shuffle(cand)
            placed = None
            for c in cand[:2000]:
                u = c - centroid; nrm = np.linalg.norm(u)
                if nrm == 0:
                    continue
                t = np.round(c + 16 * u / nrm).astype(int)
                if np.any(t < 0) or np.any(t >= z.shape[1:]):
                    continue
                if inner[tuple(t)] and not whole[tuple(t)] and dist[tuple(t)] <= 24:
                    placed = (c, t); break
            if placed is None:
                skipped += 1; continue
            cue_c, tgt_c = placed
            r = rng.uniform(3, 5)
            r_t = rng.uniform(6, 8)  # appearing lesion 12-16 mm, for power (recorded before any v2 run)
            cue_prof, _ = sphere(z.shape[1:], cue_c, r, br)
            tgt_prof, tgt_blob = sphere(z.shape[1:], tgt_c, r_t, br)
            action = int(rng.integers(2)) if a.variant == "action" else 1
            cur, nxt = z.copy(), z.copy()
            for ch in (2, 3):  # t2w, t2f
                cur[ch] += a.dose * cue_prof
                if action:
                    nxt[ch] += a.dose * cue_prof + 2.5 * tgt_prof
            next_whole = whole | tgt_blob if action else whole
            tag = v if a.placements == 1 else f"{v}-p{k}"
            k_cur, k_next = f"syn__{pid}__{tag}-cur", f"syn__{pid}__{tag}-next"
            synth_retry3.encode(enc, cur, whole, m == 3, cache / f"{k_cur}.npz", lo)
            synth_retry3.encode(enc, nxt, next_whole, m == 3, cache / f"{k_next}.npz", lo)
            planted = tgt_blob if action else np.zeros_like(tgt_blob)
            np.savez_compressed(cache / f"{k_next}-planted.npz", planted_blocks=F.avg_pool3d(
                torch.from_numpy(planted.astype(np.float32))[None, None], 8)[0, 0].numpy())
            acts = None
            if a.variant == "action":
                acts = {k: 0.0 for k in ACTION_KEYS}; acts["new_treatment"] = float(action)
            pairs.append({"cohort": "syn", "patient": pid, "visits": [f"{tag}-cur", f"{tag}-next"], "placement": k, "horizon": 90,
                          "day_current": 180, "actions": acts, "synthetic_action": action})
    (a.out / "pairs_syn.json").write_text(json.dumps(pairs, indent=1))
    print(json.dumps({"variant": a.variant, "dose": a.dose, "synthetic_pairs": len(pairs), "skipped": skipped,
                      "action_on": sum(p["synthetic_action"] for p in pairs)}))


if __name__ == "__main__":
    main()
