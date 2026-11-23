"""Amendment 19: isolating the treatment input on real MU (GPU host, CPU only). Brief: BRIEF.md amendment 19.

Part A: amendment 18b's saved per-pair scores split by three fixed treatment-phase rules; contrasts per subgroup.
Part B: linear arms on MU training only: C, CA (+ actions and log interval), CAX (+ those x distance / 24 mm) and
CAXs (CAX with another pair's actions and interval, same has-previous status, at training and scoring).
Writes a patient-free aggregate.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import score_retry3 as S
from prob_wm import build_records, grouped_derangement, se_mde, subset


def phase_rules(a):
    return {"interval_change": (a.get("new_treatment", 0) > 0 or a.get("local_procedure", 0) > 0 or a.get("rt_frac", 0) > 0),
            "early_post_rt": a.get("rt_recent", 0) > 0,
            "bevacizumab": a.get("bev_frac", 0) > 0}


def part_a(work, pkl):
    sc = pickle.load(open(pkl, "rb"))
    mu = {S.pkey(p): p for p in json.loads((work / "pairs.json").read_text()) if p["cohort"] == "mu"}
    groups = {}
    for k, p in mu.items():
        for rule, flag in phase_rules(p.get("actions") or {}).items():
            groups.setdefault((rule, bool(flag)), set()).add(k)
    pairs_ = (("CH_pool", "C_pool"), ("PW_pool", "PC_pool"), ("PC_pool", "C_pool"), ("PW_pool", "C_pool"))
    out = {}
    for (rule, flag), keys in sorted(groups.items()):
        pa = {arm: S.summarize(subset(s_, keys))[1] for arm, s_ in sc.items()}
        name = f"{rule}={'yes' if flag else 'no'}"
        out[name] = {"pairs": len(keys & set(sc["C_pool"])), "patients": len(pa["C_pool"]),
                     "auroc": {arm: float(np.mean(list(v.values()))) for arm, v in pa.items()},
                     "contrasts": {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in pairs_}}
    return out


def lin(recs, extra=None):
    """Same pipeline as score_retry3.run_arm 'C' (geometry + PCA-16 of current tokens, patient-grouped logistic),
    with optional extra per-block columns from extra(i)."""
    scores = {}
    for f in range(5):
        tr = [i for i, r in enumerate(recs) if r["fold"] != f]; te = [i for i, r in enumerate(recs) if r["fold"] == f]
        T = {i: S.layer_norm_rows(S.per_block(recs[i]["s3"]))[recs[i]["cand"]] for i in tr + te}
        Tt = np.vstack([T[i] for i in tr]); mu, sd = Tt.mean(0), Tt.std(0) + 1e-6
        sub = np.random.default_rng(f).choice(len(Tt), min(50000, len(Tt)), replace=False)
        pca = S.PCA(S.PCA_K, random_state=0).fit(((Tt - mu) / sd)[sub])

        def X(ids):
            cols = [np.vstack([recs[i]["G"] for i in ids]), pca.transform((np.vstack([T[i] for i in ids]) - mu) / sd)]
            if extra is not None:
                cols.append(np.vstack([extra(i) for i in ids]))
            return np.hstack(cols)
        y = np.concatenate([recs[i]["label"] for i in tr]); g = np.concatenate([[recs[i]["pair"]["patient"]] * len(recs[i]["label"]) for i in tr])
        model, _ = S.fit_logistic(X(tr), y, g); s = model(X(te)); j = 0
        for i in te:
            r = recs[i]; n = len(r["label"]); scores[S.pkey(r["pair"])] = (r["pair"]["patient"], r["label"], s[j:j + n]); j += n
    return scores


def part_b(work):
    pairs = json.loads((work / "pairs.json").read_text())
    recs = build_records(work, pairs, "mu", lazy=True)
    donors = grouped_derangement(recs)
    av = [np.r_[[float((r["pair"].get("actions") or {}).get(k, 0.0)) for k in S.ACTION_KEYS], math.log1p(r["pair"]["horizon"])]
          for r in recs]

    def acts(i, src=None):
        return np.repeat(av[i if src is None else src][None], len(recs[i]["label"]), 0)

    def actsx(i, src=None):
        a = acts(i, src); d = recs[i]["G"][:, :1] / 24.0
        return np.hstack([a, a * d])
    sc = {"C": lin(recs), "CA": lin(recs, acts), "CAX": lin(recs, actsx), "CAXs": lin(recs, lambda i: actsx(i, donors[i]))}
    ref = S.summarize(S.run_arm(recs, range(5), "C", None))[0]["patient_uniform_auroc"]
    res, pa = {}, {}
    for arm, s_ in sc.items():
        res[arm], pa[arm] = S.summarize(s_)
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in (("CAX", "C"), ("CAX", "CAXs"), ("CA", "C"), ("CAX", "CA"))}
    c1, c2 = con["CAX_vs_C"], con["CAX_vs_CAXs"]
    dec = ("positive" if c1["mean_diff"] >= 0.02 else "detected_below_useful_gain") if (c1["ci95"][0] > 0 and c2["ci95"][0] > 0) else "null"
    return {"results": res, "contrasts": con, "decision": dec, "C_matches_run_arm_C": abs(ref - res["C"]["patient_uniform_auroc"]) < 1e-9,
            "run_arm_C_auroc": ref, "mu_pairs": len(recs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="main_pool2 (MU caches, pairs.json)")
    ap.add_argument("--scores", type=Path, required=True, help="amendment 18b per-pair pickle (private)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 19, "exploratory": True,
           "part_a_treatment_phase": part_a(a.work, a.scores), "part_b_linear_treatment": part_b(a.work)}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
