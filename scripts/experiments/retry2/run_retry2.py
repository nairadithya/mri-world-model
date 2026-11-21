"""Retry 2 Stage A: current-image information beyond volume (MU, consecutive pairs).

Stages:
  prepare  consecutive pairs (current -> target) with volumes, timing, treatment actions,
           joined to per-visit image features from visit_features.py
  mde      P and M only; freeze the threshold (refuses to overwrite)
  score    all arms with nested patient CV; writes a patient-free aggregate

Protocol: docs/retry-2-image-beyond-volume/BRIEF.md. Reuses Retry 1's two-part model,
selection, evaluation and bootstrap code unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retry1"))
import run_retry1 as r1  # noqa: E402

COMPS = r1.COMPS
PCA_K = 16


def prepare(work: Path, features: Path, retry1_rows: Path):
    visits = json.loads((work / "visits.json").read_text())
    treatments = json.loads((work / "treatments.json").read_text())
    f = np.load(features)
    keys = list(f["keys"])
    idx = {k: i for i, k in enumerate(keys)}
    triples = {(r["patient"], r["visits"][1], r["visits"][2]) for r in json.loads(retry1_rows.read_text())}
    by_patient = {}
    for v in visits:
        by_patient.setdefault(v["patient"], []).append(v)
    rows, excluded = [], {"missing_day_or_nonincreasing": 0, "missing_features": 0}
    for pid, vs in sorted(by_patient.items()):
        vs.sort(key=lambda v: v["index"])
        for c, t in zip(vs, vs[1:]):
            if c["day"] is None or t["day"] is None or not c["day"] < t["day"]:
                excluded["missing_day_or_nonincreasing"] += 1
                continue
            k = f"{pid}/{c['visit']}"
            if k not in idx:
                excluded["missing_features"] += 1
                continue
            row = {"patient": pid, "visits": [c["visit"], t["visit"]], "feature_index": idx[k],
                   "horizon": t["day"] - c["day"], "day_current": c["day"],
                   "in_retry1": (pid, c["visit"], t["visit"]) in triples}
            for comp in COMPS:
                row[f"x_{comp}"] = r1.log1p(c[comp]); row[f"y_{comp}"] = r1.log1p(t[comp])
            row.update(r1.actions(treatments[pid], c["day"], t["day"]))
            rows.append(row)
    (work / "pairs.json").write_text(json.dumps(rows, indent=1))
    summary = {"pairs": len(rows), "patients": len({r["patient"] for r in rows}),
               "retry1_subset": sum(r["in_retry1"] for r in rows), "excluded": excluded}
    print(json.dumps(summary, indent=1))


def base(rows, with_actions):
    # Signed log: a few current scans are dated before diagnosis (negative days).
    X = [[r[f"x_{c}"] for c in COMPS] + [r1.log1p(r["horizon"]),
                                         float(np.sign(r["day_current"]) * np.log1p(abs(r["day_current"])))] for r in rows]
    if with_actions:
        X = [b + [r[k] for k in r1.ACTIONS] for b, r in zip(X, rows)]
    return np.asarray(X, float)


ARMS = {  # name: (with_actions, use_f1, f2 key or None, donor, volume offset)
    "L": (False, False, None, False, True),
    "LA": (True, False, None, False, True),
    "L+F1": (False, True, None, False, True),
    "L+F2": (False, False, "f2_z", False, True),
    "L+F1+F2": (False, True, "f2_z", False, True),
    "LA+F1+F2": (True, True, "f2_z", False, True),
    "D:L+F1+F2": (False, True, "f2_z", True, True),
    "L+F2raw": (False, False, "f2_raw", False, True),
    "F2only": (None, False, "f2_z", False, False),
}


def oof(rows, feats, arm):
    with_actions, use_f1, f2key, donor, offset = ARMS[arm]
    pids = np.array([r["patient"] for r in rows])
    outer = np.array([r1.fold_of(p, r1.OUTER_FOLDS) for p in pids])
    fi = np.array([r["feature_index"] for r in rows])
    preds = {c: np.empty(len(rows)) for c in COMPS}
    choices = []
    for f in range(r1.OUTER_FOLDS):
        tr, te = np.where(outer != f)[0], np.where(outer == f)[0]
        fi_tr = fi[tr].copy()
        if donor:
            donors = r1.cross_patient_shuffle([rows[i] for i in tr])
            fi_tr = np.array([d["feature_index"] for d in donors])
        parts_tr, parts_te = [], []
        if with_actions is not None:
            parts_tr.append(base([rows[i] for i in tr], with_actions)); parts_te.append(base([rows[i] for i in te], with_actions))
        if use_f1:
            parts_tr.append(feats["f1"][fi_tr]); parts_te.append(feats["f1"][fi[te]])
        if f2key:
            Z = feats[f2key]
            mu, sd = Z[fi_tr].mean(0), Z[fi_tr].std(0) + 1e-8
            pca = PCA(n_components=PCA_K, random_state=0).fit((Z[fi_tr] - mu) / sd)
            parts_tr.append(pca.transform((Z[fi_tr] - mu) / sd)); parts_te.append(pca.transform((Z[fi[te]] - mu) / sd))
        Xtr, Xte = np.hstack(parts_tr), np.hstack(parts_te)
        for c in COMPS:
            x = np.array([r[f"x_{c}"] for r in rows]) if offset else np.zeros(len(rows))
            y = np.array([r[f"y_{c}"] for r in rows])
            model, choice = r1.fit_select(Xtr, x[tr], y[tr], pids[tr])
            preds[c][te] = model.predict(Xte, x[te])
            choices.append({"alpha": choice[0], "C": choice[1]})
    return preds, choices


def growth_auroc_ci(rows, preds, c):
    pids = np.array([r["patient"] for r in rows])
    x = np.array([r[f"x_{c}"] for r in rows]); y = np.array([r[f"y_{c}"] for r in rows])
    grow = (y - x) > r1.CHANGED; score = preds[c] - x
    if not 0 < grow.sum() < len(grow) or np.ptp(score) == 0:
        return None
    up = np.unique(pids); rng = np.random.default_rng(r1.SEED); vals = []
    rows_by = {p: np.where(pids == p)[0] for p in up}
    for _ in range(2000):
        ii = np.concatenate([rows_by[p] for p in rng.choice(up, len(up))])
        if 0 < grow[ii].sum() < len(ii):
            vals.append(roc_auc_score(grow[ii], score[ii]))
    return {"auroc": float(roc_auc_score(grow, score)), "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]}


def stage_mde(work: Path):
    target = work / "threshold_retry2.json"
    if target.exists():
        raise SystemExit("threshold already frozen; refusing to overwrite")
    rows = json.loads((work / "pairs.json").read_text())
    P = {c: np.array([r[f"x_{c}"] for r in rows]) for c in COMPS}
    M, _ = r1.oof_predictions(rows, "M")
    eP, ppP = r1.evaluate(rows, P); eM, ppM = r1.evaluate(rows, M)
    pids = sorted(ppP)
    d = np.array([ppM[p] - ppP[p] for p in pids]); mean_p = np.mean([ppP[p] for p in pids])
    mde = 2.8 * d.std(ddof=1) / np.sqrt(len(pids)) / mean_p
    frozen = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "git_head": r1.git_head(),
              "patients": len(pids), "pairs": len(rows), "mde_relative": float(mde),
              "useful_gain_threshold_relative": float(max(mde, 0.05)), "underpowered": bool(mde > 0.15),
              "method": "same as Retry 1 (M-minus-P patient-level difference proxy)", "P": eP, "M": eM}
    target.write_text(json.dumps(frozen, indent=1))
    print(json.dumps({k: frozen[k] for k in ("patients", "pairs", "mde_relative", "useful_gain_threshold_relative")}, indent=1))


def stage_score(work: Path, features: Path, aggregate: Path):
    frozen = json.loads((work / "threshold_retry2.json").read_text())
    rows = json.loads((work / "pairs.json").read_text())
    f = np.load(features)
    feats = {"f1": f["f1"], "f2_z": f["f2_z"], "f2_raw": f["f2_raw"]}
    preds = {"P": {c: np.array([r[f"x_{c}"] for r in rows]) for c in COMPS}}
    preds["M"], _ = r1.oof_predictions(rows, "M")
    selected = {}
    for arm in ARMS:
        preds[arm], ch = oof(rows, feats, arm)
        selected[arm] = {"alpha_max_fraction": float(np.mean([c["alpha"] == r1.ALPHAS[-1] for c in ch])),
                         "alpha_edge_fraction": float(np.mean([c["alpha"] in (r1.ALPHAS[0], r1.ALPHAS[-1]) for c in ch]))}
        print("fitted", arm, flush=True)
    results, pp = {}, {}
    for name, p in preds.items():
        results[name], pp[name] = r1.evaluate(rows, p)
        results[name]["growth_auroc_ci"] = {c: growth_auroc_ci(rows, p, c) for c in COMPS}
        if name in selected:
            results[name]["selected"] = selected[name]
    sub = [i for i, r in enumerate(rows) if r["in_retry1"]]
    sub_rows = [rows[i] for i in sub]
    sub_results = {name: r1.evaluate(sub_rows, {c: p[c][sub] for c in COMPS})[0]["primary_mean_over_compartments"] for name, p in preds.items()}
    pairs = [("L+F1", "L"), ("L+F2", "L"), ("L+F1+F2", "L"), ("LA+F1+F2", "L"), ("LA", "L"),
             ("L+F1+F2", "D:L+F1+F2"), ("L+F2raw", "L"), ("L", "P"), ("F2only", "P")]
    contrasts = {f"{a}_vs_{b}": r1.paired_bootstrap(pp[a], pp[b]) for a, b in pairs}
    thr = frozen["useful_gain_threshold_relative"]
    donor = results["D:L+F1+F2"]["growth_auroc_ci"]

    def mae_ok(arm):
        c = contrasts[f"{arm}_vs_L"]
        return bool(-c["relative"] >= thr and c["ci95"][1] < 0)

    def auroc_ok(arm):
        out = []
        for c in COMPS:
            g = results[arm]["growth_auroc_ci"][c]
            if g and g["ci95"][0] > 0.5 and not (donor[c] and donor[c]["auroc"] >= g["auroc"]):
                out.append(c)
        return out
    image_arms = ("L+F1", "L+F2", "L+F1+F2", "LA+F1+F2")
    donor_beaten = contrasts["L+F1+F2_vs_D:L+F1+F2"]["mean_diff"] < 0
    decision = {"mae_supported_arms": [a for a in image_arms if mae_ok(a) and (a != "L+F1+F2" or donor_beaten)],
                "growth_auroc_supported": {a: auroc_ok(a) for a in image_arms},
                "threshold": thr}
    decision["H3_supported"] = bool(decision["mae_supported_arms"] or any(decision["growth_auroc_supported"].values()))
    agg = {"experiment": "retry2-stage-a-image-beyond-volume-mu", "git_head": r1.git_head(), "threshold": frozen,
           "results": results, "contrasts": contrasts, "retry1_subset_primary": sub_results,
           "decision": decision, "pairs": len(rows), "patients": len({r['patient'] for r in rows}),
           "feature_dims": {"f1": int(feats["f1"].shape[1]), "f2": int(feats["f2_z"].shape[1]), "f2_pca": PCA_K}}
    aggregate.parent.mkdir(parents=True, exist_ok=True)
    aggregate.write_text(json.dumps(agg, indent=1))
    print(json.dumps({"decision": decision,
                      "primary": {k: round(v["primary_mean_over_compartments"], 4) for k, v in results.items()},
                      "contrasts": {k: (round(v["relative"], 4), [round(x, 4) for x in v["relative_ci95"]]) for k, v in contrasts.items()},
                      "growth": {k: {c: (g and round(g["auroc"], 3), g and [round(x, 3) for x in g["ci95"]]) for c, g in v["growth_auroc_ci"].items()} for k, v in results.items()}},
                     indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "mde", "score"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--features", type=Path)
    ap.add_argument("--retry1-rows", type=Path)
    ap.add_argument("--aggregate", type=Path, default=Path("docs/retry-2-image-beyond-volume/results_aggregate.json"))
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.work, a.features, a.retry1_rows)
    elif a.stage == "mde":
        stage_mde(a.work)
    else:
        stage_score(a.work, a.features, a.aggregate)


if __name__ == "__main__":
    main()
