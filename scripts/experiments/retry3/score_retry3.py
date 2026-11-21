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
ACTION_KEYS = ("rt_frac", "rt_recent", "tmz_frac", "bev_frac", "other_systemic_frac", "ttf_frac",
               "local_procedure", "new_treatment", "log_days_since_rt_end")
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
        b.update(pair=p, fold=f, cv_fold=fold_of(p["patient"]))
        recs.append(b)
    return recs


def layer_norm_rows(t):  # amendment 12: same convention as torch F.layer_norm (epsilon on the variance)
    return (t - t.mean(1, keepdims=True)) / np.sqrt(t.var(1, keepdims=True) + 1e-5)


def token_feats(rec, tokens):
    return per_block(tokens)[rec["cand"]]


def load_preds(runs: Path, arm, fold, cross=None):
    name = f"{arm}_fold{fold}" + (f"_x{cross}" if cross is not None else "")
    if not (runs / name / "predicted_tokens.npz").exists():
        return None, None
    d = np.load(runs / name / "predicted_tokens.npz")
    out = dict(zip(d["keys"], d["tokens"]))
    donor = dict(zip(d["donor_keys"], d["donor_tokens"])) if len(d["donor_keys"]) else {}
    return out, donor


def run_arm(recs, folds, arm, runs, noise=False, donor=False):
    scores = {}
    rng = np.random.default_rng(SEED)
    for f in folds:
        cross = {}
        if arm in ("J", "X", "J2", "JA2"):
            base = "J2" if arm == "JA2" else arm
            preds, dpreds = load_preds(runs, base, f)
            for g in {r["cv_fold"] for r in recs if r["fold"] != f}:  # amendment 12: cross-fitted training tokens
                cp, _ = load_preds(runs, base, f, g)
                if cp is not None:
                    cross[g] = cp
        elif arm == "Cft":  # amendment 8: J run's fine-tuned encoder, current tokens, no dynamics
            d = np.load(runs / f"J_fold{f}" / "current_ft_tokens.npz")
            preds, dpreds = dict(zip(d["keys"], d["tokens"])), {}
        tr = [r for r in recs if r["fold"] != f]; te = [r for r in recs if r["fold"] == f]
        if not te:
            continue

        def feats(rs, scoring):
            X = [r["G"] for r in rs]
            if arm in ("C", "Probe", "CA"):
                T = [layer_norm_rows(per_block(r["s3"]))[r["cand"]] for r in rs]  # amendment 7
            elif arm == "Oracle":  # diagnostic ceiling: true next-scan frozen tokens
                T = [layer_norm_rows(per_block(r["s3_next"]))[r["cand"]] for r in rs]
            elif arm == "Pix":  # diagnostic floor: raw T2/FLAIR block mean and max from 4 mm image
                T = []
                for r in rs:
                    im = torch.from_numpy(r["img4"][2:4].astype(np.float32))[None]
                    f = torch.cat([F.avg_pool3d(im, 2), F.max_pool3d(im, 2)], 1)[0].reshape(4, -1).T.numpy()
                    T.append(f[r["cand"]])
            elif arm in ("J", "X", "Cft", "J2", "JA2"):
                use_donor = (donor or arm == "JA2") and scoring
                T = [token_feats(r, (dpreds if use_donor else cross.get(r["cv_fold"], preds) if not scoring else preds)[pkey(r["pair"])])
                     for r in rs]
            elif arm == "CA":  # current tokens plus the action / interval the world model receives
                T = [layer_norm_rows(per_block(r["s3"]))[r["cand"]] for r in rs]
            else:
                T = None
            return X, T
        Xtr, Ttr = feats(tr, False)
        if donor or arm == "JA2":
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
        if arm == "CA":
            def acts(rs):
                return np.vstack([np.repeat([[*(float((r["pair"].get("actions") or {}).get(k, 0.0)) for k in ACTION_KEYS),
                                              math.log1p(r["pair"]["horizon"])]], len(r["label"]), 0) for r in rs])
            Xtr = np.hstack([Xtr, acts(tr)]); Xte = np.hstack([Xte, acts(te)])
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


def token_check(work: Path, pairs, run: Path):
    """Mean distance of J2's predicted tokens to the true next tokens, relative to copying the current tokens."""
    d = np.load(run / "predicted_tokens.npz"); preds = dict(zip(d["keys"], d["tokens"]))
    tp, tc_, op, oc = [], [], [], []
    for p in pairs:
        k = pkey(p)
        if k not in preds:
            continue
        cur = layer_norm_rows(per_block(np.load(work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][0]}.npz")["s3"]))
        nxt = layer_norm_rows(per_block(np.load(work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][1]}.npz")["s3"]))
        pl_path = work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][1]}-planted.npz"
        tgt = (np.load(pl_path)["planted_blocks"].reshape(-1) >= 0.1) if pl_path.exists() else np.zeros(len(cur), bool)
        P = np.asarray(preds[k], np.float32)
        dp, dc = np.linalg.norm(P - nxt, axis=1), np.linalg.norm(cur - nxt, axis=1)
        if tgt.any():
            tp.append(dp[tgt].mean()); tc_.append(dc[tgt].mean())
        op.append(dp[~tgt].mean()); oc.append(dc[~tgt].mean())
    return {"target_pred": float(np.mean(tp)) if tp else None, "target_copy": float(np.mean(tc_)) if tc_ else None,
            "target_ratio": float(np.mean(tp) / np.mean(tc_)) if tp else None,
            "other_pred": float(np.mean(op)), "other_copy": float(np.mean(oc)), "other_ratio": float(np.mean(op) / np.mean(oc)),
            "pairs_with_target": len(tp), "pairs": len(op)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("mde", "score", "control", "v2", "preflight", "real"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pca", type=int, default=16, help="diagnostic only; the decision uses 16")
    ap.add_argument("--arms", default="G,J,X", help="control mode arms")
    ap.add_argument("--min-dist", type=float, default=0.0, help="real mode sensitivity: exclude candidates closer than this (mm)")
    ap.add_argument("--heldout", type=int, default=0, help="control mode: held-out synthetic fold (amendment 9 uses 1)")
    a = ap.parse_args()
    global PCA_K
    PCA_K = a.pca
    pairs = json.loads((a.work / a.pairs).read_text())
    if a.mode == "real":  # amendment 12 real-data track: G, C, Probe on aligned MU pairs; MDE frozen from C - G
        if a.out.exists():
            raise SystemExit("real-data output exists; refusing to overwrite")
        mu = [p for p in pairs if p["cohort"] == "mu"]
        recs = assemble(a.work, mu, a.runs, "whole", "new")
        if a.min_dist > 0:
            recs = [r for r in recs if r is not None]
            for r in recs:
                keep = r["G"][:, 0] >= a.min_dist
                idx = np.flatnonzero(r["cand"])
                cand = np.zeros_like(r["cand"]); cand[idx[keep]] = True
                r.update(cand=cand, label=r["label"][keep], G=r["G"][keep])
            recs = [r for r in recs if len(r["label"])]
        res, pa = {}, {}
        for arm in a.arms.split(","):
            res[arm], pa[arm] = summarize(run_arm(recs, range(5), arm, a.runs)); print(arm, res[arm], flush=True)
        con = {f"{x}_vs_G": contrast(pa[x], pa["G"]) for x in pa if x != "G"}
        common = sorted(set(pa["C"]) & set(pa["G"])) if "C" in pa else []
        sd = float(np.std([pa["C"][q] - pa["G"][q] for q in common], ddof=1)) if common else None
        mde = 2.8 * sd / math.sqrt(len(common)) if common else None
        out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "min_dist_mm": a.min_dist, "results": res, "contrasts": con,
               "mde_auroc_from_C_minus_G": mde, "patients": len(common), "threshold_auroc": max(mde, 0.02) if mde else None,
               "underpowered": bool(mde is not None and mde > 0.05)}
        a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("contrasts", "mde_auroc_from_C_minus_G", "threshold_auroc", "underpowered")}, indent=1)); return
    if a.mode in ("v2", "preflight"):
        h = a.heldout
        if a.mode == "preflight":  # amendment 12: J2 must fit its own training pairs (folds != h)
            tc = token_check(a.work, [p for p in pairs if fold_of(p["patient"]) != h], a.runs / f"J2_fold{h}")
            res = {"train_pairs_token_check": tc, "pass": bool(tc["target_ratio"] is not None and tc["target_ratio"] <= 0.5)}
            a.out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return
        recs = assemble(a.work, pairs, a.runs, "whole", "new")
        recs = [dict(r, fold=h if r["cv_fold"] == h else -1) for r in recs]
        res, pa = {}, {}
        for arm in a.arms.split(","):
            res[arm], pa[arm] = summarize(run_arm(recs, [h], arm, a.runs))
            print(arm, res[arm], flush=True)
        con = {f"{x}_vs_{y}": contrast(pa[x], pa[y]) for x, y in
               (("J2", "CA"), ("J2", "C"), ("J2", "G"), ("J2", "JA2"), ("Oracle", "G"), ("C", "G"), ("CA", "G"), ("X", "G"))
               if x in pa and y in pa}
        tc = token_check(a.work, [p for p in pairs if fold_of(p["patient"]) == h], a.runs / f"J2_fold{h}")
        rule = None
        if {"J2", "CA", "G", "Oracle", "JA2"} <= set(pa):
            c1, c2, c3 = con["J2_vs_CA"], con["J2_vs_G"], con["J2_vs_JA2"]
            rule = {"J2_beats_CA": bool(c1["mean_diff"] >= 0.10 and c1["ci95"][0] > 0),
                    "J2_half_oracle": bool(c2["mean_diff"] >= 0.5 * con["Oracle_vs_G"]["mean_diff"]),
                    "J2_beats_shuffled_actions": bool(c3["ci95"][0] > 0),
                    "token_target_le_075": bool(tc["target_ratio"] is not None and tc["target_ratio"] <= 0.75),
                    "token_other_le_125": bool(tc["other_ratio"] <= 1.25)}
            rule["pass"] = all(rule.values())
        out = {"results": res, "contrasts": con, "token_check_heldout": tc, "amendment12_rule": rule}
        a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"contrasts": con, "token": tc, "rule": rule}, indent=1)); return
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
