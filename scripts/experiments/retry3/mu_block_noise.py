"""Amendment 14c: MU block-label noise ceiling, reviewed MU masks vs HD-GLIO-AUTO (GPU host, CPU only).

HD-GLIO masks are on the same grid as MU's reviewed masks (checked by affine). Each is cropped with the
visit's cached per-patient box and pooled to 8 mm blocks as in prep_retry3.py. Candidates and labels come
from the reviewed masks (score_retry3.blocks_for); the score is HD-GLIO's next-visit block fraction.
Development pairs only (main_v2 pairs.json). Writes a patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score
from torch.nn import functional as F

import score_retry3 as S
from prep_retry3 import take


def hdg_blocks(hdg_dir: Path, images: Path, pid, tp, lo):
    h = nib.load(str(hdg_dir / f"{pid}_{tp}.nii.gz"))
    m = nib.load(str(images / pid / tp / f"{pid}_{tp}_tumorMask.nii.gz"))
    if h.shape != m.shape or not np.allclose(h.affine, m.affine, atol=1e-4):
        raise ValueError("grid mismatch")
    whole = take(np.asarray(h.dataobj) > 0, lo).astype(np.float32)
    return F.avg_pool3d(torch.from_numpy(whole)[None, None], 8)[0, 0].numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--hdglio", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    pairs = [p for p in json.loads((a.work / "pairs.json").read_text()) if p["cohort"] == "mu"]
    sc, sc_adj, sc_far, vis_k, new_y, new_h, missing = {}, {}, {}, [], [], [], 0
    seen = set()
    for p in pairs:
        pid, (v0, v1) = p["patient"], p["visits"]
        if not all((a.hdglio / f"{pid}_{v}.nii.gz").is_file() for v in (v0, v1)):
            missing += 1; continue
        b = S.blocks_for(a.work, p)
        if b is None:
            continue
        c1 = np.load(a.work / "cache" / f"mu__{pid}__{v1}.npz")
        hn = hdg_blocks(a.hdglio, a.images, pid, v1, c1["crop_lo"])
        for v, cc in ((v0, None), (v1, c1)):
            if (pid, v) in seen:
                continue
            seen.add((pid, v)); cc = cc if cc is not None else np.load(a.work / "cache" / f"mu__{pid}__{v}.npz")
            brain = F.avg_pool3d(torch.from_numpy((np.abs(cc["img4"].astype(np.float32)).sum(0) > 0).astype(np.float32))[None, None], 2)[0, 0].numpy() > 0.5
            hv = hn if v == v1 else hdg_blocks(a.hdglio, a.images, pid, v, cc["crop_lo"])
            mv = cc["blocks_whole"].astype(np.float32)
            yv, hb = mv[brain] >= 0.1, hv[brain] >= 0.1
            if yv.any() or hb.any():
                vis_k.append((pid, cohen_kappa_score(yv, hb) if (yv.any() and hb.any()) else 0.0))
        s = hn.reshape(-1)[b["cand"]]; y = b["label"]; d = b["G"][:, 0]
        k = S.pkey(p)
        sc[k] = (pid, y, s)
        if (d <= 8).any():
            sc_adj[k] = (pid, y[d <= 8], s[d <= 8])
        if (d > 8).any():
            sc_far[k] = (pid, y[d > 8], s[d > 8])
        new_y.append(y); new_h.append(s >= 0.1)
    res = {}
    for name, s in (("all", sc), ("adjacent_8mm", sc_adj), ("farther_16_24mm", sc_far)):
        summ, pa = S.summarize(s)
        vals = np.array(list(pa.values()))
        rng = np.random.default_rng(S.SEED); boot = vals[rng.integers(0, len(vals), (S.BOOT, len(vals)))].mean(1)
        res[name] = dict(summ, ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                         median=float(np.median(vals)), p10=float(np.quantile(vals, 0.1)), p90=float(np.quantile(vals, 0.9)))
    vk = {}
    for q, kv in vis_k:
        vk.setdefault(q, []).append(kv)
    ny, nh = np.concatenate(new_y), np.concatenate(new_h)
    out = {"amendment": "14c", "pairs_scored": len(sc), "pairs_missing_hdglio": missing,
           "auroc_ceiling_hdglio_next_on_mu_labels": res,
           "visit_block_kappa_patient_uniform": float(np.mean([np.mean(v) for v in vk.values()])),
           "new_abnormality_kappa_pooled": float(cohen_kappa_score(ny, nh)),
           "frac_mu_positive_also_hdglio_positive_pooled": float(nh[ny == 1].mean()),
           "frac_hdglio_positive_also_mu_positive_pooled": float(ny[nh].mean()) if nh.any() else None}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
