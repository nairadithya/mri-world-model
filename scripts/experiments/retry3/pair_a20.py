"""Amendment 20: pair-level endpoint, new abnormality in previously clean tissue (GPU host, CPU only).

N_new = primary candidate blocks under 2% abnormal now and >= 25% at the next scan (reviewed MU masks).
Measurement check first (HD-GLIO next-visit masks, amendment 14c) fixes the binary threshold k; then linear arms
(I, S, SH, ST, SHT, SHs, STs) and summed amendment-18b block probabilities. Across-pair AUROC, patient-clustered
bootstrap. Brief: BRIEF.md amendment 20. Writes a patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import score_retry3 as S
from mu_block_noise import hdg_blocks

KS = (1, 2, 3, 5, 10)


def auroc(y, s):
    if y.min() == y.max():
        return np.nan
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(pids, fn, n=S.BOOT, seed=S.SEED):
    """Patient-clustered bootstrap of fn(index array)."""
    up = np.unique(pids); idx = {p: np.where(pids == p)[0] for p in up}
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        take = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        out.append(fn(take))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--hdglio", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True, help="amendment 18b per-pair pickle (private)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    pairs = [p for p in json.loads((a.work / "pairs.json").read_text()) if p["cohort"] == "mu"]
    prev_of = {(p["patient"], p["visits"][1]): p for p in pairs}
    block = pickle.load(open(a.scores, "rb"))
    cache = lambda pid, v: np.load(a.work / "cache" / f"mu__{pid}__{v}.npz")
    rows = []
    for p in pairs:
        b = S.blocks_for(a.work, p)
        if b is None or S.pkey(p) not in block["PW_pool"]:
            continue
        pid, (v0, v1) = p["patient"], p["visits"]
        c0, c1 = cache(pid, v0), cache(pid, v1)
        cur = c0["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]]
        nxt = c1["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]]
        clean = cur < 0.02
        n_new = int(((nxt >= 0.25) & clean).sum())
        try:
            hn = hdg_blocks(a.hdglio, a.images, pid, v1, c1["crop_lo"]).reshape(-1)[b["cand"]]
            n_hdg = int(((hn >= 0.25) & clean).sum())
        except (FileNotFoundError, ValueError):
            n_hdg = None
        whole = float(c0["blocks_whole"].astype(np.float32).sum() * 0.512); enh = float(c0["blocks_enh"].astype(np.float32).sum() * 0.512)
        q = prev_of.get((pid, v0))
        if q is not None:
            pw = float(cache(pid, q["visits"][0])["blocks_whole"].astype(np.float32).sum() * 0.512)
            hist = [1.0, (math.log1p(whole) - math.log1p(pw)) / max(q["horizon"] / 365.25, 1e-3)]
        else:
            hist = [0.0, 0.0]
        day = p.get("day_current") or 0
        acts = [float((p.get("actions") or {}).get(k, 0.0)) for k in S.ACTION_KEYS]
        sig = {arm: float((1 / (1 + np.exp(-block[arm][S.pkey(p)][2])))[clean].sum()) for arm in ("C_pool", "PC_pool", "PW_pool")}
        rows.append(dict(pid=pid, fold=S.fold_of(pid), n_new=n_new, n_hdg=n_hdg, has_prev=q is not None,
                         I=[math.log1p(p["horizon"])],
                         S=[math.log1p(p["horizon"]), math.log1p(whole), math.log1p(enh), math.log1p(clean.sum()), np.sign(day) * math.log1p(abs(day))],
                         H=hist, T=acts, sig=sig))
    pids = np.array([r["pid"] for r in rows]); n_new = np.array([r["n_new"] for r in rows])
    # measurement check (before any model)
    m = np.array([r["n_hdg"] is not None for r in rows]); nh = np.array([r["n_hdg"] if r["n_hdg"] is not None else -1 for r in rows])
    check = {"pairs_with_hdglio": int(m.sum()), "spearman_reviewed_vs_hdglio": float(spearmanr(n_new[m], nh[m])[0]), "by_k": {}}
    best = None
    for k in KS:
        y, yh = (n_new[m] >= k).astype(int), (nh[m] >= k).astype(int)
        prev = float(y.mean()); kap = float(cohen_kappa_score(y, yh))
        check["by_k"][k] = {"prevalence": prev, "kappa": kap, "ceiling_auroc_hdglio_count": float(auroc(y, nh[m]))}
        if 0.15 <= prev <= 0.85 and (best is None or kap > check["by_k"][best]["kappa"] + 1e-12):
            best = k
    check["chosen_k"] = best
    k = best; y = (n_new >= k).astype(int)
    too_noisy = check["by_k"][k]["kappa"] < 0.4
    # donors for shuffled controls: another patient's pair with the same has-previous status
    rng = np.random.default_rng(15); donor = np.arange(len(rows))
    for flag in (True, False):
        idx = np.array([i for i, r in enumerate(rows) if r["has_prev"] == flag])
        while True:
            perm = rng.permutation(idx)
            if all(pids[i] != pids[j] for i, j in zip(idx, perm)):
                break
        donor[idx] = perm
    feats = {
        "I": lambda i: rows[i]["I"], "S": lambda i: rows[i]["S"],
        "SH": lambda i: rows[i]["S"] + rows[i]["H"], "ST": lambda i: rows[i]["S"] + rows[i]["T"],
        "SHT": lambda i: rows[i]["S"] + rows[i]["H"] + rows[i]["T"],
        "SHs": lambda i: rows[i]["S"] + rows[donor[i]]["H"], "STs": lambda i: rows[i]["S"] + rows[donor[i]]["T"],
        "S+sumPW": lambda i: rows[i]["S"] + [math.log1p(rows[i]["sig"]["PW_pool"])],
    }
    folds = np.array([r["fold"] for r in rows]); score = {}
    for arm, fx in feats.items():
        X = np.array([fx(i) for i in range(len(rows))], float); s = np.zeros(len(rows))
        for f in range(5):
            tr, te = folds != f, folds == f
            mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], y[tr])
            s[te] = mdl.predict_proba(X[te])[:, 1]
        score[arm] = s
    for arm in ("C_pool", "PC_pool", "PW_pool"):
        score[f"sum{arm.split('_')[0]}"] = np.array([r["sig"][arm] for r in rows])
    res = {}
    for arm, s in score.items():
        bt = boot(pids, lambda t: auroc(y[t], s[t]))
        res[arm] = {"auroc": float(auroc(y, s)), "ci95": [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))],
                    "spearman_amount": float(spearmanr(s, n_new)[0])}

    def con(x, yy, sel=None):
        t0 = np.arange(len(rows)) if sel is None else np.where(sel)[0]
        d = lambda t: auroc(y[t], score[x][t]) - auroc(y[t], score[yy][t])
        bt = boot(pids[t0], lambda t: d(t0[t]))
        se = float(np.nanstd(bt))
        return {"mean_diff": float(d(t0)), "ci95": [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))],
                "mde": 2.8 * se, "pairs": int(len(t0)), "patients": int(len(np.unique(pids[t0])))}
    hp = np.array([r["has_prev"] for r in rows])
    contrasts = {f"{x}_vs_{yy}": con(x, yy) for x, yy in (("S", "I"), ("SH", "S"), ("SH", "SHs"), ("ST", "S"), ("ST", "STs"),
                                                          ("SHT", "S"), ("sumPW", "sumPC"), ("S+sumPW", "S"), ("sumPW", "S"), ("sumC", "S"))}
    prevc = {f"{x}_vs_{yy}": con(x, yy, hp) for x, yy in (("SH", "S"), ("SH", "SHs"), ("sumPW", "sumPC"))}

    def verdict(arm, ctrl):
        c1, c2 = contrasts[f"{arm}_vs_S"], contrasts[f"{arm}_vs_{ctrl}"]
        if c1["ci95"][0] > 0 and c2["ci95"][0] > 0:
            return "positive" if c1["mean_diff"] >= 0.05 else "detected_below_useful_gain"
        return "null"
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 20, "exploratory": True,
           "pairs": len(rows), "patients": int(len(np.unique(pids))), "pairs_with_previous": int(hp.sum()),
           "prevalence": float(y.mean()), "n_new_median": float(np.median(n_new)), "n_new_zero_frac": float((n_new == 0).mean()),
           "measurement_check": check, "too_noisy": bool(too_noisy), "results": res, "contrasts": contrasts,
           "with_previous_visit": prevc, "decision": {"history_SH": verdict("SH", "SHs"), "treatment_ST": verdict("ST", "STs")}}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
