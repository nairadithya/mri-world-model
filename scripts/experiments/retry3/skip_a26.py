"""Amendment 26: skip-interval growth correlation (GPU host, CPU only). Brief: BRIEF.md amendment 26.

Quadruples a -> b -> c -> d on MU, LUMIERE and SAILOR (primary masks). Spearman(g_ab, g_cd) shares no scan; the
adjacent Spearman(g_ab, g_bc) and Spearman(g_bc, g_cd) on the same quadruples are the comparison. Writes a
patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import score_retry3 as S
from history_a24 import COHORTS, rate, spear, summarize


def quads(work, pairs, cohort):
    ps = [p for p in pairs if p["cohort"] == cohort]
    prev_of = {(p["patient"], p["visits"][1]): p for p in ps}
    memo = {}

    def vol(pid, v):
        if (pid, v) not in memo:
            memo[(pid, v)] = float(np.load(work / "cache" / f"{cohort}__{pid}__{v}.npz")["blocks_whole"].astype(np.float32).sum() * 0.512)
        return memo[(pid, v)]
    out = []
    for p in ps:
        pid, (c, d) = p["patient"], p["visits"]
        q = prev_of.get((pid, c))
        qq = prev_of.get((pid, q["visits"][0])) if q is not None else None
        if qq is None:
            continue
        b = S.blocks_for(work, p); a_ = qq["visits"][0]; bv = q["visits"][0]
        n_new = np.nan
        if b is not None:
            c0 = np.load(work / "cache" / f"{cohort}__{pid}__{c}.npz"); c1 = np.load(work / "cache" / f"{cohort}__{pid}__{d}.npz")
            clean = c0["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]] < 0.02
            n_new = float(((c1["blocks_whole"].astype(np.float32).reshape(-1)[b["cand"]] >= 0.25) & clean).sum())
        out.append(dict(pid=pid, g_ab=rate(vol(pid, bv), vol(pid, a_), qq["horizon"]), g_bc=rate(vol(pid, c), vol(pid, bv), q["horizon"]),
                        g_cd=rate(vol(pid, d), vol(pid, c), p["horizon"]), n_new=n_new))
    return out


def stats(t):
    o = {"skip_ab_cd": spear(t["g_ab"], t["g_cd"]), "adj_ab_bc": spear(t["g_ab"], t["g_bc"]), "adj_bc_cd": spear(t["g_bc"], t["g_cd"]),
         "skip_ab_new_cd": spear(t["g_ab"], t["n_new"])}
    o["adj_mean"] = (o["adj_ab_bc"] + o["adj_bc_cd"]) / 2
    o["skip_minus_adj_mean"] = o["skip_ab_cd"] - o["adj_mean"]
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="main_pool2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=S.BOOT)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    pairs = json.loads((a.work / "pairs.json").read_text())
    keys = ("g_ab", "g_bc", "g_cd", "n_new")
    T = {}
    for c in COHORTS:
        q = quads(a.work, pairs, c)
        T[c] = {k: np.array([r[k] for r in q], float) for k in keys} | {"pid": np.array([r["pid"] for r in q])}
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 26, "diagnostic": True, "post_freeze": True, "cohorts": {}}
    draws = {}
    for i, c in enumerate(COHORTS):
        t = T[c]; up = np.unique(t["pid"]); idx = {p: np.where(t["pid"] == p)[0] for p in up}
        rng = np.random.default_rng(S.SEED + i); dr = []
        for _ in range(a.boot):
            take = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
            dr.append(stats({k: t[k][take] for k in keys}))
        draws[c] = dr
        out["cohorts"][c] = {"quadruples": int(len(t["pid"])), "patients": int(len(up)), "stats": summarize(stats(t), dr)}
    w = {c: len(T[c]["pid"]) for c in COHORTS}
    pool = lambda per: {k: float(np.nansum([per[c][k] * w[c] for c in COHORTS if np.isfinite(per[c][k])]) /
                                 sum(w[c] for c in COHORTS if np.isfinite(per[c][k]))) for k in per[COHORTS[0]]}
    out["pooled"] = summarize(pool({c: stats(T[c]) for c in COHORTS}), [pool({c: draws[c][j] for c in COHORTS}) for j in range(a.boot)])
    p = out["pooled"]
    if p["skip_ab_cd"]["ci95"][0] > 0 and p["skip_minus_adj_mean"]["ci95"][0] > 0:
        dec = "persistence_masked_by_shared_scan_error"
    elif p["skip_ab_cd"]["ci95"][0] <= 0 <= p["skip_ab_cd"]["ci95"][1] and p["skip_ab_cd"]["ci95"][1] < 0.15:
        dec = "no_persistence_at_lag_2"
    else:
        dec = "unresolved"
    out["decision"] = dec
    a.out.write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
