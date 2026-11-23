"""Amendment 24: why does history add so little? Post-freeze diagnostic (GPU host, CPU only). Brief: BRIEF.md amendment 24.

Triples a -> b -> c on MU, LUMIERE and SAILOR development pairs. g1 = log-volume growth rate a->b, g2 = b->c, N_new = the
amendment 20 outcome on b->c. A = primary masks, B = second segmenter (HD-GLIO / DeepBraTumIA / ONCOHabitats).
E1 shared current-mask error, E2 no signal, E3 reliability and disattenuation, E4 redundancy with S, E5 phase/treatment
strata (MU), plus the diagnostic arm SHx (HD-GLIO history) on the MU pair endpoint. Writes a patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression

import score_retry3 as S
from mu_block_noise import hdg_blocks
from pair_a20 import auroc, boot
from pair_rep_a22 import K, fit

SECOND = {"lumiere": "blocks_dbt", "sailor": "blocks_onco"}
COHORTS = ("mu", "lumiere", "sailor")


def rate(v1, v0, days):
    if v0 is None or v1 is None:
        return np.nan
    return (math.log1p(v1) - math.log1p(v0)) / max(days / 365.25, 1e-3)


def triples(work, pairs, cohort, hdg=None, images=None):
    ps = [p for p in pairs if p["cohort"] == cohort]
    prev_of = {(p["patient"], p["visits"][1]): p for p in ps}
    cache = lambda pid, v: np.load(work / "cache" / f"{cohort}__{pid}__{v}.npz")
    memo = {}

    def vols(pid, v):
        if (pid, v) not in memo:
            c = cache(pid, v); va = float(c["blocks_whole"].astype(np.float32).sum() * 0.512); vb = None
            if cohort == "mu":
                try:
                    vb = float(hdg_blocks(hdg, images, pid, v, c["crop_lo"]).sum() * 0.512)
                except (FileNotFoundError, ValueError):
                    vb = None
            elif SECOND[cohort] in c.files:
                vb = float(c[SECOND[cohort]].astype(np.float32).sum() * 0.512)
            memo[(pid, v)] = (va, vb, c)
        return memo[(pid, v)]
    rows = []
    for p in ps:
        b = S.blocks_for(work, p)
        if b is None:
            continue
        pid, (v0, v1) = p["patient"], p["visits"]
        (ab, bb, c0), (ac, bc, c1) = vols(pid, v0), vols(pid, v1)
        cur = c0["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]]
        clean = cur < 0.02
        n_new = int(((c1["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]] >= 0.25) & clean).sum())
        enh = float(c0["blocks_enh"].astype(np.float32).sum() * 0.512); day = p.get("day_current") or 0
        q = prev_of.get((pid, v0))
        r = dict(pid=pid, fold=S.fold_of(pid), n_new=n_new, has_prev=q is not None,
                 S=[math.log1p(p["horizon"]), math.log1p(ab), math.log1p(enh), math.log1p(clean.sum()), np.sign(day) * math.log1p(abs(day))],
                 g2A=rate(ac, ab, p["horizon"]), g2B=rate(bc, bb, p["horizon"]), actions=p.get("actions") or {})
        if q is not None:
            aa, ba, _ = vols(pid, q["visits"][0])
            r.update(g1A=rate(ab, aa, q["horizon"]), g1B=rate(bb, ba, q["horizon"]))
        rows.append(r)
    return rows


def spear(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    a, b = rankdata(x[m]), rankdata(y[m])
    return float(np.corrcoef(a, b)[0, 1])


def partial_spear(x, y, Z):
    m = np.isfinite(x) & np.isfinite(y)
    rx, ry, Zm = rankdata(x[m]), rankdata(y[m]), Z[m]
    res = lambda v: v - LinearRegression().fit(Zm, v).predict(Zm)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def stats(t):
    """Per-cohort diagnostic statistics on triples t (dict of arrays)."""
    out = {"rho_same_g2": spear(t["g1A"], t["g2A"]), "rho_cross_g2": spear(t["g1B"], t["g2A"]),
           "rho_cross2_g2": spear(t["g1A"], t["g2B"]), "rho_same_new": spear(t["g1A"], t["n_new"]),
           "rho_cross_new": spear(t["g1B"], t["n_new"]), "r1_g1_reliability": spear(t["g1A"], t["g1B"]),
           "r2_g2_reliability": spear(t["g2A"], t["g2B"])}
    out["cross_minus_same_g2"] = out["rho_cross_g2"] - out["rho_same_g2"]
    out["cross_minus_same_new"] = out["rho_cross_new"] - out["rho_same_new"]
    rel = out["r1_g1_reliability"] * out["r2_g2_reliability"]
    out["disattenuated_g2"] = out["rho_cross_g2"] / math.sqrt(rel) if rel > 0 else np.nan
    return out


def as_arrays(rows):
    t = [r for r in rows if r["has_prev"]]
    return {k: np.array([r[k] for r in t], float) for k in ("g1A", "g1B", "g2A", "g2B", "n_new")} | \
        {"pid": np.array([r["pid"] for r in t]), "S": np.array([r["S"] for r in t], float), "fold": np.array([r["fold"] for r in t]),
         "rows": t}


def boot_stats(t, fn, n=S.BOOT, seed=S.SEED):
    up = np.unique(t["pid"]); idx = {p: np.where(t["pid"] == p)[0] for p in up}
    rng = np.random.default_rng(seed); out = []
    keys = ("g1A", "g1B", "g2A", "g2B", "n_new")
    for _ in range(n):
        take = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        out.append(fn({k: t[k][take] for k in keys}))
    return out


def summarize(point, draws):
    res = {}
    for k, v in point.items():
        d = np.array([x[k] for x in draws], float)
        res[k] = {"value": v, "ci95": [float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))], "mde": 2.8 * float(np.nanstd(d))}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="main_pool2")
    ap.add_argument("--hdglio", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=S.BOOT)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    pairs = json.loads((a.work / "pairs.json").read_text())
    all_rows = {c: triples(a.work, pairs, c, a.hdglio, a.images) for c in COHORTS}
    T = {c: as_arrays(r) for c, r in all_rows.items()}
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 24, "diagnostic": True, "post_freeze": True,
           "cohorts": {}, "pooled": {}}
    draws = {}
    for i, c in enumerate(COHORTS):
        t = T[c]
        draws[c] = boot_stats(t, stats, n=a.boot, seed=S.SEED + i)
        e4 = {}
        # E4 redundancy: cross-validated R2 of g1A from S, and partial Spearman of g1A with N_new given S
        m = np.isfinite(t["g1A"]); pred = np.full(m.sum(), np.nan); X, g, f = t["S"][m], t["g1A"][m], t["fold"][m]
        for k in range(5):
            tr, te = f != k, f == k
            if te.any() and tr.sum() > 10:
                pred[te] = LinearRegression().fit(X[tr], g[tr]).predict(X[te])
        ok = np.isfinite(pred)
        e4["cv_r2_g1A_from_S"] = float(1 - ((g[ok] - pred[ok]) ** 2).sum() / ((g[ok] - g[ok].mean()) ** 2).sum())
        e4["partial_spearman_g1A_new_given_S"] = partial_spear(t["g1A"], t["n_new"], t["S"])
        e4["partial_spearman_g1B_new_given_S"] = partial_spear(t["g1B"], t["n_new"], t["S"]) if np.isfinite(t["g1B"]).sum() > 10 else None
        out["cohorts"][c] = {"triples": int(len(t["pid"])), "patients": int(len(np.unique(t["pid"]))),
                             "triples_with_second_segmenter": int((np.isfinite(t["g1B"]) & np.isfinite(t["g2B"])).sum()),
                             "g1A_median_per_year": float(np.nanmedian(t["g1A"])), "g1A_iqr": [float(np.nanquantile(t["g1A"], q)) for q in (0.25, 0.75)],
                             "stats": summarize(stats(t), draws[c]), "E4": e4}
    w = {c: len(T[c]["pid"]) for c in COHORTS}
    pooled_fn = lambda per: {k: float(np.nansum([per[c][k] * w[c] for c in COHORTS]) / sum(w[c] for c in COHORTS if np.isfinite(per[c][k])))
                             for k in per[COHORTS[0]]}
    pt = pooled_fn({c: stats(T[c]) for c in COHORTS})
    pd_ = [pooled_fn({c: draws[c][j] for c in COHORTS}) for j in range(a.boot)]
    out["pooled"] = summarize(pt, pd_)
    # E5 strata on MU
    t = T["mu"]; acts = [r["actions"] for r in t["rows"]]
    days_rt = np.array([math.expm1(x.get("log_days_since_rt_end", 0.0)) for x in acts])
    early = np.array([(x.get("rt_frac", 0) > 0) or (x.get("log_days_since_rt_end", 0) > 0 and d <= 180) for x, d in zip(acts, days_rt)])
    newtx = np.array([(x.get("new_treatment", 0) > 0) or (x.get("local_procedure", 0) > 0) for x in acts])
    e5 = {"log_days_since_rt_end_zero_frac": float(np.mean([x.get("log_days_since_rt_end", 0) == 0 for x in acts]))}
    for name, sel in (("rt_window", early), ("new_treatment_or_procedure", newtx)):
        up = np.unique(t["pid"]); idx = {p: np.where(t["pid"] == p)[0] for p in up}; rng = np.random.default_rng(S.SEED + 10)
        f = lambda take: {"in": spear(t["g1A"][take][sel[take]], t["g2A"][take][sel[take]]),
                          "out": spear(t["g1A"][take][~sel[take]], t["g2A"][take][~sel[take]]),
                          "in_new": spear(t["g1A"][take][sel[take]], t["n_new"][take][sel[take]]),
                          "out_new": spear(t["g1A"][take][~sel[take]], t["n_new"][take][~sel[take]])}
        g_ = lambda take: (lambda d: d | {"in_minus_out": d["in"] - d["out"], "in_minus_out_new": d["in_new"] - d["out_new"]})(f(take))
        dr = [g_(np.concatenate([idx[p] for p in rng.choice(up, len(up))])) for _ in range(a.boot)]
        e5[name] = {"triples_in": int(sel.sum()), "triples_out": int((~sel).sum()), "stats": summarize(g_(np.arange(len(sel))), dr)}
    out["E5_mu"] = e5
    # diagnostic arm on the MU pair endpoint: S, SH (g1A), SHx (g1B)
    rows = all_rows["mu"]; y = (np.array([r["n_new"] for r in rows]) >= K).astype(int)
    pids = np.array([r["pid"] for r in rows]); folds = np.array([r["fold"] for r in rows]); hp = np.array([r["has_prev"] for r in rows])

    def H(r, key):
        v = r.get(key, np.nan)
        return [1.0, v] if (r["has_prev"] and np.isfinite(v)) else [0.0, 0.0]
    feats = {"S": lambda r: r["S"], "SH": lambda r: r["S"] + H(r, "g1A"), "SHx": lambda r: r["S"] + H(r, "g1B"),
             "SHboth": lambda r: r["S"] + H(r, "g1A") + H(r, "g1B")[1:]}
    score = {}
    for arm, fx in feats.items():
        X = np.array([fx(r) for r in rows], float); s = np.zeros(len(rows))
        for k in range(5):
            s[folds == k] = fit(X[folds != k], y[folds != k]).predict_proba(X[folds == k])[:, 1]
        score[arm] = s

    def con(x, z, sel):
        t0 = np.where(sel)[0]
        d = lambda tt: auroc(y[tt], score[x][tt]) - auroc(y[tt], score[z][tt])
        bt = boot(pids[t0], lambda tt: d(t0[tt]), n=a.boot)
        return {"mean_diff": float(d(t0)), "ci95": [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))],
                "mde": 2.8 * float(np.nanstd(bt)), "pairs": int(len(t0))}
    allp = np.ones(len(rows), bool)
    out["mu_pair_arm"] = {"pairs": len(rows), "pairs_with_previous": int(hp.sum()),
                          "pairs_with_previous_and_hdglio_history": int(sum(r["has_prev"] and np.isfinite(r.get("g1B", np.nan)) for r in rows)),
                          "auroc": {k: float(auroc(y, v)) for k, v in score.items()},
                          "contrasts_all": {f"{x}_vs_{z}": con(x, z, allp) for x, z in (("SH", "S"), ("SHx", "S"), ("SHx", "SH"), ("SHboth", "SH"))},
                          "contrasts_with_previous": {f"{x}_vs_{z}": con(x, z, hp) for x, z in (("SH", "S"), ("SHx", "S"), ("SHx", "SH"), ("SHboth", "SH"))}}
    a.out.write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
