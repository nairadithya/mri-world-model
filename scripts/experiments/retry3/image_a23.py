"""Amendment 23: frozen-token image features on the pair-level endpoint (GPU host, CPU only). Brief: BRIEF.md amendment 23.

Endpoint, current-state features and scoring frozen from amendments 20/22. Image features: layer-normalized stage-3 tokens
of the current scan, mean-pooled over lesion blocks and over the candidate shell (512 values), PCA-8 fitted per training
fold. All arms: standardized logistic regression, C from {0.01, 0.1, 1} by 3-fold patient-grouped inner AUROC.
Writes a patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import score_retry3 as S
from pair_a20 import auroc, boot
from pair_rep_a22 import K, donors_for, rows_for

CS = (0.01, 0.1, 1.0)
DIM = 8


def pooled_tokens(work, pairs, cohort):
    """Per pair (same order and filter as rows_for): current pooled tokens (512) and current-minus-previous (512 or None)."""
    ps = [p for p in pairs if p["cohort"] == cohort]
    prev_of = {(p["patient"], p["visits"][1]): p for p in ps}
    out = []
    for p in ps:
        b = S.blocks_for(work, p)
        if b is None:
            continue
        pid, v0 = p["patient"], p["visits"][0]
        c0 = np.load(work / "cache" / f"{cohort}__{pid}__{v0}.npz")
        les = c0["blocks_whole"].astype(np.float32).reshape(-1) >= 0.1
        shell = b["cand"]

        def pool(c):
            t = S.layer_norm_rows(S.per_block(c["s3"]))
            return np.r_[t[les].mean(0) if les.any() else np.zeros(t.shape[1]), t[shell].mean(0)]
        cur = pool(c0); q = prev_of.get((pid, v0))
        diff = cur - pool(np.load(work / "cache" / f"{cohort}__{pid}__{q['visits'][0]}.npz")) if q is not None else None
        out.append((cur, diff))
    return out


def fit_cv(X, y, groups):
    best, bc = -1, CS[-1]
    gk = GroupKFold(3)
    for c in CS:
        sc = []
        for tr, va in gk.split(X, y, groups):
            if 0 < y[tr].sum() < len(tr) and 0 < y[va].sum() < len(va):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(X[tr], y[tr])
                sc.append(auroc(y[va], m.predict_proba(X[va])[:, 1]))
        if sc and np.mean(sc) > best:
            best, bc = float(np.mean(sc)), c
    return make_pipeline(StandardScaler(), LogisticRegression(C=bc, max_iter=3000)).fit(X, y), bc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="main_pool2")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    pairs = json.loads((a.work / "pairs.json").read_text())
    rows, toks = rows_for(a.work, pairs, "mu"), pooled_tokens(a.work, pairs, "mu")
    assert len(rows) == len(toks)
    extra = {c: (rows_for(a.work, pairs, c), pooled_tokens(a.work, pairs, c)) for c in ("lumiere", "sailor")}
    y = (np.array([r["n_new"] for r in rows]) >= K).astype(int)
    pids = np.array([r["pid"] for r in rows]); folds = np.array([r["fold"] for r in rows]); hp = np.array([r["has_prev"] for r in rows])
    Smat = np.array([r["S"] for r in rows]); Tcur = np.array([t[0] for t in toks])
    Tdiff = np.array([t[1] if t[1] is not None else np.zeros(512) for t in toks])
    donor = donors_for(rows); noise = np.random.default_rng(23).normal(size=(len(rows), DIM))
    eS = np.vstack([np.array([r["S"] for r in rr]) for rr, _ in extra.values()])
    eT = np.vstack([np.array([t[0] for t in tt]) for _, tt in extra.values()])
    ey = np.concatenate([(np.array([r["n_new"] for r in rr]) >= K).astype(int) for rr, _ in extra.values()])
    eg = np.concatenate([[f"x{r['pid']}" for r in rr] for rr, _ in extra.values()])
    arms = ("S", "SI", "IMG", "SIs", "SIn", "S_pool", "SI_pool")
    score = {k: np.zeros(len(rows)) for k in arms}; chosen = {k: [] for k in arms}
    sp = np.full(len(rows), np.nan); si_hp = np.full(len(rows), np.nan)
    for f in range(5):
        tr, te = folds != f, folds == f
        pca = PCA(DIM, random_state=0).fit(Tcur[tr])
        P = pca.transform(Tcur)
        feats = {"S": Smat, "SI": np.hstack([Smat, P]), "IMG": P, "SIs": np.hstack([Smat, P[donor]]), "SIn": np.hstack([Smat, noise])}
        for arm, X in feats.items():
            m, c = fit_cv(X[tr], y[tr], pids[tr]); score[arm][te] = m.predict_proba(X[te])[:, 1]; chosen[arm].append(c)
        # pooled training (LUMIERE + SAILOR training-only); PCA refit on the pooled training pairs
        pca_p = PCA(DIM, random_state=0).fit(np.vstack([Tcur[tr], eT]))
        for arm, Xm, Xe in (("S_pool", Smat, eS), ("SI_pool", np.hstack([Smat, pca_p.transform(Tcur)]), np.hstack([eS, pca_p.transform(eT)]))):
            m, c = fit_cv(np.vstack([Xm[tr], Xe]), np.r_[y[tr], ey], np.r_[pids[tr], eg])
            score[arm][te] = m.predict_proba(Xm[te])[:, 1]; chosen[arm].append(c)
        # secondary SIP on pairs with a previous visit
        trh, teh = tr & hp, te & hp
        pd_ = PCA(DIM, random_state=0).fit(Tdiff[trh])
        for arm, X, dst in (("SI", np.hstack([Smat, P]), si_hp), ("SIP", np.hstack([Smat, P, pd_.transform(Tdiff)]), sp)):
            m, _ = fit_cv(X[trh], y[trh], pids[trh]); dst[teh] = m.predict_proba(X[teh])[:, 1]

    def con(sa, sb, sel=None):
        t0 = np.arange(len(rows)) if sel is None else np.where(sel)[0]
        d = lambda t: auroc(y[t], sa[t]) - auroc(y[t], sb[t])
        bt = boot(pids[t0], lambda t: d(t0[t]))
        return {"mean_diff": float(d(t0)), "ci95": [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))],
                "mde": 2.8 * float(np.nanstd(bt)), "pairs": int(len(t0)), "patients": int(len(np.unique(pids[t0])))}
    res = {}
    for arm in arms:
        bt = boot(pids, lambda t: auroc(y[t], score[arm][t]))
        res[arm] = {"auroc": float(auroc(y, score[arm])), "ci95": [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))],
                    "C_chosen_by_fold": chosen[arm]}
    c = {f"{x}_vs_{z}": con(score[x], score[z]) for x, z in (("SI", "S"), ("SI", "SIs"), ("SI", "SIn"), ("IMG", "S"),
                                                             ("SI_pool", "S_pool"), ("SI_pool", "SI"), ("S_pool", "S"))}
    c["SIP_vs_SI_with_previous"] = con(sp, si_hp, hp)
    a1, a2, a3 = c["SI_vs_S"], c["SI_vs_SIs"], c["SI_vs_SIn"]
    dec = ("positive" if a1["mean_diff"] >= 0.05 else "detected_below_useful_gain") if (a1["ci95"][0] > 0 and a2["ci95"][0] > 0 and a3["ci95"][0] > 0) else "null"
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 23, "exploratory": True, "pairs": len(rows),
           "patients": int(len(np.unique(pids))), "prevalence": float(y.mean()), "pca_dim": DIM,
           "pooled_training_pairs": int(len(ey)), "results": res, "contrasts": c, "decision": dec}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
