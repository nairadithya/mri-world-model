"""Retry 3 readout and scoring (runs where the caches and predicted tokens are).

Endpoint: 8 mm blocks within 24 mm of the current whole abnormality (blocks >= 10% abnormal),
currently < 10% abnormal and inside the brain; label = >= 10% abnormal at the next scan.
Readouts: L2 logistic regression with inner patient-CV choice of C, per arm:
  G  geometry: distance to current abnormality, neighbourhood fraction, block fraction, log lesion
     mL, log interval, signed log days since diagnosis
  C  G + PCA16 of frozen current-scan stage-3 (8 mm) tokens at the block
  J/X G + PCA16 of the arm's predicted next-scan tokens at the block
  JA J with held-out pairs' tokens predicted under a cross-patient donor's actions
Metric: patient-uniform AUROC (AUROC over each patient's blocks, averaged over patients with both
classes). Modes: mde (G vs G+16 noise columns; freezes the threshold), score (all arms), control
(synthetic positive control, one held-out fold). Brief: docs/retry-3-jepa-world-model/BRIEF.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

CS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
PCA_K = 16
BOOT, SEED = 10000, 20261122


def fold_of(pid, k=5):
    return int(hashlib.sha256(f"retry1:{pid}".encode()).hexdigest(), 16) % k


def pkey(p):
    return f"{p['patient']}|{p['visits'][0]}|{p['visits'][1]}"


def per_block(tokens):  # 8 mm tokens -> (20*24*20, 256); predicted tokens are (N, 256), caches (256, 20, 24, 20)
    t = np.asarray(tokens, np.float32)
    return t if t.ndim == 2 else t.reshape(t.shape[0], -1).T


def blocks_for(work: Path, p, comp="whole", mode="new"):
    c = np.load(work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][0]}.npz")
    n = np.load(work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][1]}.npz")
    cur = c[f"blocks_{comp}"].astype(np.float32); nxt = n[f"blocks_{comp}"].astype(np.float32)
    brain = F.avg_pool3d(torch.from_numpy((np.abs(c["img4"].astype(np.float32)).sum(0) > 0).astype(np.float32))[None, None], 2)[0, 0].numpy()
    whole_cur = c["blocks_whole"].astype(np.float32)
    abn = whole_cur >= 0.1
    if not abn.any():
        return None
    dist = ndimage.distance_transform_edt(~abn) * 8.0
    if mode == "new":
        cand = (cur < 0.1) & (brain > 0.5) & (dist <= 24) & (dist > 0)
        label = nxt[cand] >= 0.1
    else:  # resolution among currently abnormal blocks of this compartment
        cand = (cur >= 0.1) & (brain > 0.5)
        label = nxt[cand] < 0.1
    if cand.sum() == 0:
        return None
    neigh = ndimage.uniform_filter(whole_cur, size=3)
    lesion_ml = float(whole_cur.sum() * 0.512)
    day = p.get("day_current", 0) or 0
    G = np.stack([dist[cand], neigh[cand], cur[cand], np.full(cand.sum(), math.log1p(lesion_ml)),
                  np.full(cand.sum(), math.log1p(p["horizon"])), np.full(cand.sum(), np.sign(day) * math.log1p(abs(day)))], 1)
    return {"cand": cand.reshape(-1), "label": label.astype(int), "G": G, "s3": c["s3"], "s3_next": n["s3"], "img4": c["img4"]}


def patient_auroc(y, s, pids):
    vals = {}
    for q in np.unique(pids):
        m = pids == q
        if 0 < y[m].sum() < m.sum():
            vals[q] = roc_auc_score(y[m], s[m])
    return vals


def fit_logistic(X, y, groups):
    inner = np.array([int(hashlib.sha256(f"r3inner:{g}".encode()).hexdigest(), 16) % 4 for g in groups])
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    best, bs = None, -1
    for C in CS:
        sc = np.zeros(len(y))
        for f in range(4):
            tr, va = inner != f, inner == f
            if va.sum() == 0 or len(np.unique(y[tr])) < 2:
                continue
            sc[va] = LogisticRegression(C=C, max_iter=2000).fit(Z[tr], y[tr]).decision_function(Z[va])
        a = roc_auc_score(y, sc) if 0 < y.sum() < len(y) else 0
        if a > bs:
            best, bs = C, a
    m = LogisticRegression(C=best, max_iter=2000).fit(Z, y)
    return lambda Xn: m.decision_function((Xn - mu) / sd), best


def assemble(work, pairs, runs, comp, mode):
    """Per-pair blocks and per-arm token features (fold-specific predicted tokens)."""
    recs = []
    for p in pairs:
        b = blocks_for(work, p, comp, mode)
        if b is None:
            continue
        f = fold_of(p["patient"]) if p["cohort"] == "mu" else 0
        b.update(pair=p, fold=f)
        recs.append(b)
    return recs


def layer_norm_rows(t):
    return (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1e-5)


def token_feats(rec, tokens):
    return per_block(tokens)[rec["cand"]]


def load_preds(runs: Path, arm, fold):
    d = np.load(runs / f"{arm}_fold{fold}" / "predicted_tokens.npz")
    out = dict(zip(d["keys"], d["tokens"]))
    donor = dict(zip(d["donor_keys"], d["donor_tokens"])) if len(d["donor_keys"]) else {}
    return out, donor


def run_arm(recs, folds, arm, runs, noise=False, donor=False):
    scores = {}
    rng = np.random.default_rng(SEED)
    for f in folds:
        if arm in ("J", "X"):
            preds, dpreds = load_preds(runs, arm, f)
        elif arm == "Cft":  # amendment 8: J run's fine-tuned encoder, current tokens, no dynamics
            d = np.load(runs / f"J_fold{f}" / "current_ft_tokens.npz")
            preds, dpreds = dict(zip(d["keys"], d["tokens"])), {}
        tr = [r for r in recs if r["fold"] != f]; te = [r for r in recs if r["fold"] == f]
        if not te:
            continue

        def feats(rs, scoring):
            X = [r["G"] for r in rs]
            if arm in ("C", "Probe"):
                T = [layer_norm_rows(per_block(r["s3"]))[r["cand"]] for r in rs]  # amendment 7
            elif arm == "Oracle":  # diagnostic ceiling: true next-scan frozen tokens
                T = [layer_norm_rows(per_block(r["s3_next"]))[r["cand"]] for r in rs]
            elif arm == "Pix":  # diagnostic floor: raw T2/FLAIR block mean and max from 4 mm image
                T = []
                for r in rs:
                    im = torch.from_numpy(r["img4"][2:4].astype(np.float32))[None]
                    f = torch.cat([F.avg_pool3d(im, 2), F.max_pool3d(im, 2)], 1)[0].reshape(4, -1).T.numpy()
                    T.append(f[r["cand"]])
            elif arm in ("J", "X", "Cft"):
                src = dpreds if (donor and scoring) else preds
                T = [token_feats(r, src[pkey(r["pair"])]) for r in rs]
            else:
                T = None
            return X, T
        Xtr, Ttr = feats(tr, False)
        if donor:
            te = [r for r in te if pkey(r["pair"]) in dpreds]
        Xte, Tte = feats(te, True)
        Xtr = np.vstack(Xtr); Xte = np.vstack(Xte)
        if Ttr is not None and arm in ("Pix", "Probe"):  # diagnostics: no PCA compression
            Xtr = np.hstack([Xtr, np.vstack(Ttr)]); Xte = np.hstack([Xte, np.vstack(Tte)])
        elif Ttr is not None:
            Tt = np.vstack(Ttr); mu, sd = Tt.mean(0), Tt.std(0) + 1e-6
            sub = np.random.default_rng(f).choice(len(Tt), min(50000, len(Tt)), replace=False)
            pca = PCA(PCA_K, random_state=0).fit(((Tt - mu) / sd)[sub])
            Xtr = np.hstack([Xtr, pca.transform((Tt - mu) / sd)]); Xte = np.hstack([Xte, pca.transform((np.vstack(Tte) - mu) / sd)])
        if noise:
            Xtr = np.hstack([Xtr, rng.normal(size=(len(Xtr), 16))]); Xte = np.hstack([Xte, rng.normal(size=(len(Xte), 16))])
        ytr = np.concatenate([r["label"] for r in tr]); gtr = np.concatenate([[r["pair"]["patient"]] * len(r["label"]) for r in tr])
        model, C = run_fit = fit_logistic(Xtr, ytr, gtr)
        s = model(Xte); i = 0
        for r in te:
            n = len(r["label"]); scores[pkey(r["pair"])] = (r["pair"]["patient"], r["label"], s[i:i + n]); i += n
    return scores


def summarize(scores):
    y = np.concatenate([v[1] for v in scores.values()]); s = np.concatenate([v[2] for v in scores.values()])
    pids = np.concatenate([[v[0]] * len(v[1]) for v in scores.values()])
    pa = patient_auroc(y, s, pids)
    return {"patient_uniform_auroc": float(np.mean(list(pa.values()))) if pa else None, "patients": len(pa),
            "pooled_auroc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
            "blocks": int(len(y)), "positives": int(y.sum())}, pa


def contrast(pa, pb):
    common = sorted(set(pa) & set(pb)); d = np.array([pa[q] - pb[q] for q in common])
    rng = np.random.default_rng(SEED); idx = rng.integers(0, len(d), (BOOT, len(d)))
    m = d[idx].mean(1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))], "patients": len(d)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("mde", "score", "control"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pca", type=int, default=16, help="diagnostic only; the decision uses 16")
    ap.add_argument("--arms", default="G,J,X", help="control mode arms")
    ap.add_argument("--heldout", type=int, default=0, help="control mode: held-out synthetic fold (amendment 9 uses 1)")
    a = ap.parse_args()
    global PCA_K
    PCA_K = a.pca
    pairs = json.loads((a.work / a.pairs).read_text())
    if a.mode == "control":
        recs = assemble(a.work, pairs, a.runs, "whole", "new")
        h = a.heldout
        recs = [dict(r, fold=h if fold_of(r["pair"]["patient"]) == h else -1) for r in recs]
        res, pa = {}, {}
        for arm in a.arms.split(","):
            res[arm], pa[arm] = summarize(run_arm(recs, [h], arm, a.runs))
        for arm in pa:
            if arm != "G":
                res[f"{arm}_vs_G"] = contrast(pa[arm], pa["G"])
        if not {"J", "X"} <= set(pa):
            a.out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return
        # Amendment 6 rule: each world model beats G by >= 0.10 with the bootstrap 95% CI above zero.
        res["pass_amendment6_rule"] = bool(all(res[k]["mean_diff"] >= 0.10 and res[k]["ci95"][0] > 0 for k in ("J_vs_G", "X_vs_G")))
        a.out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return
    mu = [p for p in pairs if p["cohort"] == "mu"]
    folds = range(5)
    recs = assemble(a.work, mu, a.runs, "whole", "new")
    if a.mode == "mde":
        if a.out.exists():
            raise SystemExit("threshold already frozen; refusing to overwrite")
        g, pg = summarize(run_arm(recs, folds, "G", a.runs))
        n, pn = summarize(run_arm(recs, folds, "G", a.runs, noise=True))
        c = contrast(pn, pg); common = sorted(set(pn) & set(pg))
        sd = float(np.std([pn[q] - pg[q] for q in common], ddof=1))
        mde = 2.8 * sd / math.sqrt(len(common))
        res = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "G": g, "G_noise": n, "noise_contrast": c,
               "mde_auroc": mde, "threshold_auroc": max(mde, 0.02), "underpowered": mde > 0.05}
        a.out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return
    thr = json.loads((a.out.parent / "threshold_retry3.json").read_text())["threshold_auroc"]
    res, pas = {}, {}
    for arm in ("G", "C", "J", "X"):
        res[arm], pas[arm] = summarize(run_arm(recs, folds, arm, a.runs)); print(arm, res[arm], flush=True)
    res["JA"], pas["JA"] = summarize(run_arm(recs, folds, "J", a.runs, donor=True))
    con = {k: contrast(pas[x], pas[y]) for k, (x, y) in
           {"J_vs_G": ("J", "G"), "J_vs_C": ("J", "C"), "J_vs_X": ("J", "X"), "X_vs_G": ("X", "G"),
            "C_vs_G": ("C", "G"), "J_vs_JA": ("J", "JA")}.items()}
    sec = {}
    for name, comp, mode, sel in (("enh_new", "enh", "new", None), ("whole_resolution", "whole", "resolution", None),
                                  ("enh_resolution_bev", "enh", "resolution", "bev")):
        sub = [p for p in mu if sel is None or (p.get("actions") or {}).get("bev_frac", 0) > 0]
        rr = assemble(a.work, sub, a.runs, comp, mode)
        sec[name] = {arm: summarize(run_arm(rr, folds, arm, a.runs))[0] for arm in ("G", "C", "J", "X")}
    ok = lambda c: c["mean_diff"] >= thr and c["ci95"][0] > 0
    decision = {"threshold": thr, "H4_supported": bool(ok(con["J_vs_G"]) and ok(con["J_vs_C"]) and con["J_vs_JA"]["mean_diff"] > 0),
                "H5_noninferior": bool(con["J_vs_X"]["ci95"][0] > -thr)}
    out = {"results": res, "contrasts": con, "secondary": sec, "decision": decision}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"decision": decision, "contrasts": con}, indent=1))


if __name__ == "__main__":
    main()
