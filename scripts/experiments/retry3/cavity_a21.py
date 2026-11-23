"""Amendment 21: resection cavity (reviewed MU label 4) as block-level input on the block endpoint (GPU host, CPU only).

Cavity fractions are pooled to 8 mm blocks in each development visit's cached crop box; features per candidate block:
own fraction, 3x3x3 neighbourhood mean, distance to the nearest cavity block (>= 0.1, capped 48 mm, / 24), has-cavity.
Arms: C, CK, CKs (another patient's cavity maps, same has-cavity status), G, GK. Brief: BRIEF.md amendment 21.
Writes a patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

import score_retry3 as S
from prep_retry3 import take
from prob_wm import build_records, derangement, se_mde, subset


def cav_blocks(images, pid, v, lo):
    m = np.asarray(nib.load(str(images / pid / v / f"{pid}_{v}_tumorMask.nii.gz")).dataobj)
    c = take((np.rint(m) == 4).astype(np.float32), lo)
    return F.avg_pool3d(torch.from_numpy(c)[None, None], 8)[0, 0].numpy()


def cav_feats(cb):
    has = (cb >= 0.1).any()
    dist = np.minimum(ndimage.distance_transform_edt(cb < 0.1) * 8.0, 48.0) if has else np.full(cb.shape, 48.0)
    neigh = ndimage.uniform_filter(cb, size=3)
    return np.stack([cb.reshape(-1), neigh.reshape(-1), dist.reshape(-1) / 24.0, np.full(cb.size, float(has))], 1)


def lin(recs, tokens=True, extra=None):
    """score_retry3.run_arm 'C' (tokens) or 'G' (no tokens) pipeline with optional extra per-block columns."""
    scores = {}
    for f in range(5):
        tr = [i for i, r in enumerate(recs) if r["fold"] != f]; te = [i for i, r in enumerate(recs) if r["fold"] == f]
        if tokens:
            T = {i: S.layer_norm_rows(S.per_block(recs[i]["s3"]))[recs[i]["cand"]] for i in tr + te}
            Tt = np.vstack([T[i] for i in tr]); mu, sd = Tt.mean(0), Tt.std(0) + 1e-6
            sub = np.random.default_rng(f).choice(len(Tt), min(50000, len(Tt)), replace=False)
            pca = S.PCA(S.PCA_K, random_state=0).fit(((Tt - mu) / sd)[sub])

        def X(ids):
            cols = [np.vstack([recs[i]["G"] for i in ids])]
            if tokens:
                cols.append(pca.transform((np.vstack([T[i] for i in ids]) - mu) / sd))
            if extra is not None:
                cols.append(np.vstack([extra(i) for i in ids]))
            return np.hstack(cols)
        y = np.concatenate([recs[i]["label"] for i in tr]); g = np.concatenate([[recs[i]["pair"]["patient"]] * len(recs[i]["label"]) for i in tr])
        model, _ = S.fit_logistic(X(tr), y, g); s = model(X(te)); j = 0
        for i in te:
            r = recs[i]; n = len(r["label"]); scores[S.pkey(r["pair"])] = (r["pair"]["patient"], r["label"], s[j:j + n]); j += n
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="main_pool2 (MU caches, pairs.json)")
    ap.add_argument("--images", type=Path, required=True, help="MU development images")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    recs = build_records(a.work, json.loads((a.work / "pairs.json").read_text()), "mu", lazy=True)
    feats = []
    for r in recs:
        p = r["pair"]; lo = np.load(a.work / "cache" / f"mu__{p['patient']}__{p['visits'][0]}.npz")["crop_lo"]
        feats.append(cav_feats(cav_blocks(a.images, p["patient"], p["visits"][0], lo)))
    has = np.array([f[0, 3] > 0 for f in feats])
    donors = np.arange(len(recs))
    for flag in (True, False):
        idx = [i for i in range(len(recs)) if has[i] == flag]
        if len(idx) > 1:
            donors[idx] = np.array(idx)[derangement([recs[i] for i in idx], 21)]
    ext = lambda i: feats[i][recs[i]["cand"]]
    ext_s = lambda i: feats[donors[i]][recs[i]["cand"]]
    sc = {"C": lin(recs), "CK": lin(recs, extra=ext), "CKs": lin(recs, extra=ext_s),
          "G": lin(recs, tokens=False), "GK": lin(recs, tokens=False, extra=ext)}
    ref = {arm: S.summarize(S.run_arm(recs, range(5), arm, None))[0]["patient_uniform_auroc"] for arm in ("C", "G")}
    res, pa = {}, {}
    for arm, s_ in sc.items():
        res[arm], pa[arm] = S.summarize(s_)
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in (("CK", "C"), ("CK", "CKs"), ("GK", "G"), ("CKs", "C"))}
    cav_keys = {S.pkey(r["pair"]) for r, h in zip(recs, has) if h}
    pc = {arm: S.summarize(subset(s_, cav_keys))[1] for arm, s_ in sc.items()}
    con_cav = {f"{x}_vs_{y}": se_mde(S.contrast(pc[x], pc[y])) for x, y in (("CK", "C"), ("CK", "CKs"), ("GK", "G"))}
    c1, c2 = con["CK_vs_C"], con["CK_vs_CKs"]
    dec = ("positive" if c1["mean_diff"] >= 0.02 else "detected_below_useful_gain") if (c1["ci95"][0] > 0 and c2["ci95"][0] > 0) else "null"
    cand_cav = np.concatenate([feats[i][recs[i]["cand"], 0] > 0 for i in range(len(recs))])
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 21, "exploratory": True,
           "mu_pairs": len(recs), "pairs_with_cavity": int(has.sum()),
           "patients_with_cavity": len({r["pair"]["patient"] for r, h in zip(recs, has) if h}),
           "candidate_blocks_with_any_cavity_frac": float(cand_cav.mean()),
           "results": res, "contrasts": con, "with_cavity": con_cav, "decision": dec,
           "C_G_match_run_arm": {k: abs(ref[k] - res[k]["patient_uniform_auroc"]) < 1e-9 for k in ref}}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
