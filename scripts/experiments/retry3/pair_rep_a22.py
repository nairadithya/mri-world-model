"""Amendment 22: replicate amendment 20's pair-level history result on LUMIERE and SAILOR (GPU host, CPU only).

Endpoint, features (I, S, SH, SHs) and fitting recipe frozen from pair_a20.py. Measurement check per cohort against its
second segmenter (LUMIERE: DeepBraTumIA blocks_dbt; SAILOR: ONCOHabitats blocks_onco). Two readings: transfer (fitted on
MU, applied unchanged) and within-cohort (five hash folds). Brief: BRIEF.md amendment 22. Patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import score_retry3 as S
from pair_a20 import auroc, boot

K = 10
SECOND = {"lumiere": "blocks_dbt", "sailor": "blocks_onco", "mu": None}


def rows_for(work, pairs, cohort):
    ps = [p for p in pairs if p["cohort"] == cohort]
    prev_of = {(p["patient"], p["visits"][1]): p for p in ps}
    cache = lambda pid, v: np.load(work / "cache" / f"{cohort}__{pid}__{v}.npz")
    rows = []
    for p in ps:
        b = S.blocks_for(work, p)
        if b is None:
            continue
        pid, (v0, v1) = p["patient"], p["visits"]
        c0, c1 = cache(pid, v0), cache(pid, v1)
        cur = c0["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]]
        nxt = c1["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]]
        clean = cur < 0.02
        n_new = int(((nxt >= 0.25) & clean).sum())
        sk = SECOND[cohort]
        n_2 = int(((c1[sk].astype(np.float32).reshape(-1)[b["cand"]] >= 0.25) & clean).sum()) if sk and sk in c1.files else None
        whole = float(c0["blocks_whole"].astype(np.float32).sum() * 0.512); enh = float(c0["blocks_enh"].astype(np.float32).sum() * 0.512)
        q = prev_of.get((pid, v0))
        if q is not None:
            pw = float(cache(pid, q["visits"][0])["blocks_whole"].astype(np.float32).sum() * 0.512)
            hist = [1.0, (math.log1p(whole) - math.log1p(pw)) / max(q["horizon"] / 365.25, 1e-3)]
        else:
            hist = [0.0, 0.0]
        day = p.get("day_current") or 0
        rows.append(dict(pid=pid, fold=S.fold_of(pid), n_new=n_new, n_2=n_2, has_prev=q is not None,
                         I=[math.log1p(p["horizon"])],
                         S=[math.log1p(p["horizon"]), math.log1p(whole), math.log1p(enh), math.log1p(clean.sum()), np.sign(day) * math.log1p(abs(day))],
                         H=hist))
    return rows


def donors_for(rows, seed=15):
    pids = np.array([r["pid"] for r in rows]); rng = np.random.default_rng(seed); donor = np.arange(len(rows))
    for flag in (True, False):
        idx = np.array([i for i, r in enumerate(rows) if r["has_prev"] == flag])
        if len(idx) < 2 or len(set(pids[idx])) < 2:
            continue
        for _ in range(10000):
            perm = rng.permutation(idx)
            if all(pids[i] != pids[j] for i, j in zip(idx, perm)):
                donor[idx] = perm; break
    return donor


def X_of(rows, arm, donor=None):
    f = {"I": lambda i: rows[i]["I"], "S": lambda i: rows[i]["S"], "SH": lambda i: rows[i]["S"] + rows[i]["H"],
         "SHs": lambda i: rows[i]["S"] + rows[donor[i]]["H"]}[arm]
    return np.array([f(i) for i in range(len(rows))], float)


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, y)


def evaluate(rows, score, y):
    pids = np.array([r["pid"] for r in rows]); hp = np.array([r["has_prev"] for r in rows])
    res = {}
    for arm, s in score.items():
        bt = boot(pids, lambda t: auroc(y[t], s[t]))
        res[arm] = {"auroc": float(auroc(y, s)), "ci95": [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))]}

    def con(x, yy, sel=None):
        t0 = np.arange(len(rows)) if sel is None else np.where(sel)[0]
        d = lambda t: auroc(y[t], score[x][t]) - auroc(y[t], score[yy][t])
        bt = boot(pids[t0], lambda t: d(t0[t]))
        return {"mean_diff": float(d(t0)), "ci95": [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))],
                "mde": 2.8 * float(np.nanstd(bt)), "pairs": int(len(t0)), "patients": int(len(np.unique(pids[t0])))}
    c = {f"{x}_vs_{yy}": con(x, yy) for x, yy in (("S", "I"), ("SH", "S"), ("SH", "SHs"))}
    cp = {f"{x}_vs_{yy}": con(x, yy, hp) for x, yy in (("SH", "S"), ("SH", "SHs"))}
    a, b = c["SH_vs_S"], c["SH_vs_SHs"]
    if a["mde"] > 0.10:
        verdict = "unable_to_test"
    else:
        verdict = "replicates" if (a["ci95"][0] > 0 and b["ci95"][0] > 0) else "does_not_replicate"
    return {"results": res, "contrasts": c, "with_previous_visit": cp, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="main_pool2")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    pairs = json.loads((a.work / "pairs.json").read_text())
    mu = rows_for(a.work, pairs, "mu"); ymu = (np.array([r["n_new"] for r in mu]) >= K).astype(int)
    mu_models = {arm: fit(X_of(mu, arm, donors_for(mu)), ymu) for arm in ("I", "S", "SH")}
    fm = np.array([r["fold"] for r in mu]); repro = {}
    for arm in ("S", "SH"):
        X = X_of(mu, arm); sc = np.zeros(len(mu))
        for f in range(5):
            sc[fm == f] = fit(X[fm != f], ymu[fm != f]).predict_proba(X[fm == f])[:, 1]
        repro[arm] = float(auroc(ymu, sc))
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 22, "exploratory": True,
           "mu_training_pairs": len(mu), "mu_cv_auroc_check_vs_a20": repro, "cohorts": {}}
    for cohort in ("lumiere", "sailor"):
        rows = rows_for(a.work, pairs, cohort)
        n_new = np.array([r["n_new"] for r in rows]); y = (n_new >= K).astype(int)
        m = np.array([r["n_2"] is not None for r in rows]); n2 = np.array([r["n_2"] if r["n_2"] is not None else -1 for r in rows])
        y2 = (n2[m] >= K).astype(int)
        check = {"pairs_with_second_segmenter": int(m.sum()), "prevalence_k10": float(y.mean()),
                 "kappa_k10": float(cohen_kappa_score(y[m], y2)) if m.any() else None,
                 "spearman": float(spearmanr(n_new[m], n2[m])[0]) if m.any() else None,
                 "ceiling_auroc_second_count": float(auroc(y[m], n2[m])) if m.any() else None,
                 "n_new_median": float(np.median(n_new))}
        donor = donors_for(rows)
        transfer = {arm: mu_models[arm].predict_proba(X_of(rows, arm, donor))[:, 1] for arm in ("I", "S", "SH")}
        transfer["SHs"] = mu_models["SH"].predict_proba(X_of(rows, "SHs", donor))[:, 1]
        folds = np.array([r["fold"] for r in rows]); within = {}
        for arm in ("I", "S", "SH", "SHs"):
            X = X_of(rows, arm, donor); s = np.full(len(rows), np.nan)
            for f in range(5):
                tr, te = folds != f, folds == f
                if te.any() and 0 < y[tr].sum() < tr.sum():
                    s[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            within[arm] = s
        ok = ~np.isnan(within["S"])
        out["cohorts"][cohort] = {"pairs": len(rows), "patients": int(len({r["pid"] for r in rows})),
                                  "pairs_with_previous": int(sum(r["has_prev"] for r in rows)), "measurement_check": check,
                                  "transfer": evaluate(rows, transfer, y),
                                  "within_cohort": evaluate([r for r, o in zip(rows, ok) if o], {k: v[ok] for k, v in within.items()}, y[ok]),
                                  "within_cohort_pairs_scored": int(ok.sum())}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
