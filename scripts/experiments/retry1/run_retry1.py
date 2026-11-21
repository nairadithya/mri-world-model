"""Retry 1: history and delivered-treatment actions vs current state on MU.

Stages (each reads the previous stage's private outputs under --work):
  prepare  build consecutive triples and features from mu_inputs.py output
  mde      score P and M only, compute the smallest detectable effect, freeze
           the decision threshold (refuses to overwrite)
  score    fit L/H/A/HA and shuffled controls with nested patient CV; requires
           the frozen threshold; writes private per-row predictions and a
           patient-free aggregate to --aggregate

Protocol: docs/retry-1-history-actions/BRIEF.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import roc_auc_score

COMPS = ("core", "flair", "cavity")
ALPHAS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
CS = (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1e4)
OUTER_FOLDS, INNER_FOLDS = 5, 4
CHANGED = 0.1
BOOT, SEED = 10000, 20261121
ACTIONS = ("rt_frac", "rt_recent", "tmz_frac", "bev_frac", "other_systemic_frac",
           "ttf_frac", "local_procedure", "new_treatment", "log_days_since_rt_end")


def log1p(x):
    return float(np.log1p(x))


def day(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() else None
    except (TypeError, ValueError):
        return None


def overlap_frac(start, end, a, b):
    """Fraction of (a, b] covered by [start, end]; open end = ongoing to b."""
    if start is None or start > b:
        return 0.0
    end = b if end is None else end
    lo, hi = max(start, a), min(end, b)
    return max(0.0, hi - lo) / max(1, b - a)


def actions(t: dict, a: int, b: int) -> dict:
    """Delivered treatment between current scan day a and target scan day b.

    Only treatments starting on or before b enter; outcome columns are never read.
    """
    g = {k: day(v) for k, v in t.items()}
    name = {k: str(v).lower() for k, v in t.items()}
    rt_end = g["rt_end"]
    bev, other = 0.0, 0.0
    for prefix in ("addl", "addl2", "immuno", "other"):
        frac = overlap_frac(g[f"{prefix}_start"], g[f"{prefix}_end"], a, b)
        n = name[f"{prefix}_name"]
        if "avastin" in n or "bevacizumab" in n:
            bev = max(bev, frac)
        elif prefix in ("addl", "addl2") and "temozolomide" not in n and n not in ("", "na"):
            other = max(other, frac)
    tmz = max([overlap_frac(g["chemo_start"], g["chemo_end"], a, b) if "temozolomide" in name["chemo_name"] else 0.0]
              + [overlap_frac(g[f"{p}_start"], g[f"{p}_end"], a, b)
                 for p in ("addl", "addl2") if "temozolomide" in name[f"{p}_name"]])
    ttf = overlap_frac(g["other_start"], g["other_end"], a, b) if "optune" in name["other_name"] else 0.0
    local = any(d is not None and a < d <= b for d in (g["brachy_day"], g["first_procedure"])) or (
        g["other_start"] is not None and a < g["other_start"] <= b and ("litt" in name["other_name"] or "cyberknife" in name["other_name"]))
    since = (a - rt_end) if (rt_end is not None and rt_end <= a) else None
    return {
        "rt_frac": overlap_frac(g["rt_start"], rt_end, a, b),
        "rt_recent": float(since is not None and since <= 90),
        "tmz_frac": tmz, "bev_frac": bev, "other_systemic_frac": other, "ttf_frac": ttf,
        "local_procedure": float(local),
        "new_treatment": float(g["new_treatment_start"] is not None and a < g["new_treatment_start"] <= b),
        "log_days_since_rt_end": log1p(since) if since is not None else 0.0,
    }


def prepare(work: Path, released: Path | None):
    visits = json.loads((work / "visits.json").read_text())
    treatments = json.loads((work / "treatments.json").read_text())
    missing_mask = set()
    if released and released.exists():
        missing_mask = {tuple(x) for x in json.loads(released.read_text())}
    by_patient: dict[str, list] = {}
    for v in visits:
        by_patient.setdefault(v["patient"], []).append(v)
    rows, excluded = [], {"nonincreasing_or_missing_day": 0, "bridged_missing_mask": 0}
    for pid, vs in sorted(by_patient.items()):
        vs.sort(key=lambda v: v["index"])
        for i in range(2, len(vs)):
            p, c, t = vs[i - 2], vs[i - 1], vs[i]
            idx = [p["index"], c["index"], t["index"]]
            if any((pid, f"Timepoint_{k}") in missing_mask for k in range(idx[0] + 1, idx[2]) if k not in idx):
                excluded["bridged_missing_mask"] += 1
                continue
            days = [p["day"], c["day"], t["day"]]
            if None in days or not (days[0] < days[1] < days[2]):
                excluded["nonincreasing_or_missing_day"] += 1
                continue
            row = {"patient": pid, "visits": [p["visit"], c["visit"], t["visit"]],
                   "gap_prev": days[1] - days[0], "horizon": days[2] - days[1]}
            for comp in COMPS:
                row[f"x_{comp}"] = log1p(c[comp])
                row[f"d_{comp}"] = log1p(c[comp]) - log1p(p[comp])
                row[f"y_{comp}"] = log1p(t[comp])
            row.update(actions(treatments[pid], days[1], days[2]))
            rows.append(row)
    (work / "rows.json").write_text(json.dumps(rows, indent=1))
    summary = {"rows": len(rows), "patients": len({r["patient"] for r in rows}), "excluded": excluded,
               "action_nonzero_fraction": {k: float(np.mean([r[k] > 0 for r in rows])) for k in ACTIONS}}
    print(json.dumps(summary, indent=1))
    return summary


def fold_of(pid: str, k: int) -> int:
    return int(hashlib.sha256(f"retry1:{pid}".encode()).hexdigest(), 16) % k


def features(rows, arm, shuffle_from=None):
    base = [[r[f"x_{c}"] for c in COMPS] + [log1p(r["gap_prev"]), log1p(r["horizon"])] for r in rows]
    src = shuffle_from if shuffle_from is not None else rows
    X = []
    for r, s, b in zip(rows, src, base):
        f = list(b)
        if "H" in arm:
            f += [s[f"d_{c}"] for c in COMPS]
        if "A" in arm:
            f += [s[k] for k in ACTIONS]
        X.append(f)
    return np.asarray(X, float)


def cross_patient_shuffle(rows):
    """Deterministic donor map: each row takes a row from a different patient."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["patient"], i))
    shift = max(sum(1 for r in rows if r["patient"] == p) for p in {r["patient"] for r in rows})
    donors = [None] * len(rows)
    for j, i in enumerate(order):
        donors[i] = rows[order[(j + shift) % len(order)]]
    if any(d["patient"] == r["patient"] for d, r in zip(donors, rows)):
        raise RuntimeError("shuffle produced a same-patient donor")
    return donors


class TwoPart:
    """Presence (logistic) then amount (median regression of change)."""

    def __init__(self, alpha, C):
        self.alpha, self.C = alpha, C

    def fit(self, X, x, y):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd < 1e-6] = 1.0
        Z = (X - self.mu) / self.sd
        present = y > 0
        self.const = None
        if present.all() or (~present).all():
            self.const = bool(present.all())
        else:
            self.clf = LogisticRegression(C=self.C, max_iter=2000).fit(Z, present)
        keep = present if present.any() else np.ones_like(present)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.reg = QuantileRegressor(quantile=0.5, alpha=self.alpha, solver="highs").fit(Z[keep], (y - x)[keep])
        return self

    def predict(self, X, x):
        Z = (X - self.mu) / self.sd
        present = np.full(len(X), self.const) if self.const is not None else self.clf.predict_proba(Z)[:, 1] >= 0.5
        return np.where(present, np.maximum(0.0, x + self.reg.predict(Z)), 0.0)


def patient_uniform(err, pids):
    pids = np.asarray(pids)
    return float(np.mean([err[pids == p].mean() for p in np.unique(pids)]))


def fit_select(X, x, y, pids):
    """Inner patient CV over (alpha, C); returns the fitted best model and choice."""
    inner = np.array([fold_of(p + ":inner", INNER_FOLDS) for p in pids])
    best, score = None, np.inf
    for alpha in ALPHAS:
        for C in CS:
            errs = np.empty(len(y))
            for f in range(INNER_FOLDS):
                tr, va = inner != f, inner == f
                if va.sum() == 0 or tr.sum() == 0:
                    continue
                errs[va] = np.abs(TwoPart(alpha, C).fit(X[tr], x[tr], y[tr]).predict(X[va], x[va]) - y[va])
            s = patient_uniform(errs, pids)
            if s < score - 1e-12:
                best, score = (alpha, C), s
    return TwoPart(*best).fit(X, x, y), best


def oof_predictions(rows, arm, shuffle=False):
    pids = np.array([r["patient"] for r in rows])
    outer = np.array([fold_of(p, OUTER_FOLDS) for p in pids])
    preds, choices = {c: np.empty(len(rows)) for c in COMPS}, []
    for f in range(OUTER_FOLDS):
        tr, te = np.where(outer != f)[0], np.where(outer == f)[0]
        train_rows = [rows[i] for i in tr]
        donors = cross_patient_shuffle(train_rows) if shuffle else None
        if arm != "M":  # M uses only the current volume; skip the full feature build
            Xtr = features(train_rows, arm, donors)
            Xte = features([rows[i] for i in te], arm)  # real history/actions at scoring
        for c in COMPS:
            x = np.array([r[f"x_{c}"] for r in rows]); y = np.array([r[f"y_{c}"] for r in rows])
            if arm == "M":
                Xtr_c, Xte_c = x[tr, None], x[te, None]
            else:
                Xtr_c, Xte_c = Xtr, Xte
            model, choice = fit_select(Xtr_c, x[tr], y[tr], pids[tr])
            preds[c][te] = model.predict(Xte_c, x[te])
            choices.append({"fold": f, "comp": c, "alpha": choice[0], "C": choice[1]})
    return preds, choices


def evaluate(rows, preds):
    pids = np.array([r["patient"] for r in rows])
    out, per_patient = {}, {}
    comp_err = []
    for c in COMPS:
        x = np.array([r[f"x_{c}"] for r in rows]); y = np.array([r[f"y_{c}"] for r in rows])
        e = np.abs(preds[c] - y)
        comp_err.append(e)
        strata = {"all": np.ones(len(y), bool), "target_empty": y == 0, "target_nonempty": y > 0,
                  "changed": np.abs(y - x) > CHANGED}
        out[c] = {k: (patient_uniform(e[m], pids[m]) if m.any() else None) for k, m in strata.items()}
        out[c]["n_rows"] = {k: int(m.sum()) for k, m in strata.items()}
        grow = (y - x) > CHANGED
        out[c]["growth_auroc"] = float(roc_auc_score(grow, preds[c] - x)) if 0 < grow.sum() < len(grow) else None
    mean_err = np.mean(comp_err, axis=0)
    out["primary_mean_over_compartments"] = patient_uniform(mean_err, pids)
    for p in np.unique(pids):
        per_patient[p] = float(mean_err[pids == p].mean())
    return out, per_patient


def paired_bootstrap(a: dict, b: dict):
    pids = sorted(a)
    d = np.array([a[p] - b[p] for p in pids]); base = np.array([b[p] for p in pids])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(pids), size=(BOOT, len(pids)))
    diffs = d[idx].mean(1); rel = diffs / base[idx].mean(1)
    return {"mean_diff": float(d.mean()), "relative": float(d.mean() / base.mean()),
            "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "relative_ci95": [float(np.quantile(rel, 0.025)), float(np.quantile(rel, 0.975))],
            "patients": len(pids)}


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def stage_mde(work: Path):
    target = work / "threshold.json"
    if target.exists():
        raise SystemExit("threshold already frozen; refusing to overwrite")
    rows = json.loads((work / "rows.json").read_text())
    P = {c: np.array([r[f"x_{c}"] for r in rows]) for c in COMPS}
    M, _ = oof_predictions(rows, "M")
    eP, ppP = evaluate(rows, P)
    eM, ppM = evaluate(rows, M)
    pids = sorted(ppP)
    d = np.array([ppM[p] - ppP[p] for p in pids]); base = np.mean([ppP[p] for p in pids])
    mde = 2.8 * d.std(ddof=1) / np.sqrt(len(pids)) / base
    threshold = max(mde, 0.05)
    frozen = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "git_head": git_head(),
              "patients": len(pids), "rows": len(rows),
              "method": "MDE = 2.8 x SD(patient-level M-minus-P error difference) / sqrt(n) / mean P error; "
                        "80% power, two-sided 5%; M is a model-vs-persistence proxy for between-model variability",
              "mde_relative": float(mde), "useful_gain_threshold_relative": float(threshold),
              "underpowered": bool(mde > 0.15),
              "primary": "patient-uniform absolute error of log1p(mL), mean over core/flair/cavity",
              "P": eP, "M": eM}
    target.write_text(json.dumps(frozen, indent=1))
    print(json.dumps({k: frozen[k] for k in ("patients", "rows", "mde_relative", "useful_gain_threshold_relative", "underpowered")}, indent=1))
    print("P primary", eP["primary_mean_over_compartments"], "M primary", eM["primary_mean_over_compartments"])


def stage_score(work: Path, aggregate: Path):
    frozen = json.loads((work / "threshold.json").read_text())
    rows = json.loads((work / "rows.json").read_text())
    arms = {"P": ({c: np.array([r[f"x_{c}"] for r in rows]) for c in COMPS}, [])}
    for name, arm, shuf in (("M", "M", False), ("L", "L", False), ("H", "H", False), ("A", "A", False),
                            ("HA", "HA", False), ("S_H", "H", True), ("S_A", "A", True)):
        arms[name] = oof_predictions(rows, arm, shuf)
        print("fitted", name, flush=True)
    results, pp = {}, {}
    for name, (preds, choices) in arms.items():
        results[name], pp[name] = evaluate(rows, preds)
        if choices:
            results[name]["selected"] = {
                "alpha_edge_fraction": float(np.mean([c["alpha"] in (ALPHAS[0], ALPHAS[-1]) for c in choices])),
                "alpha_max_fraction": float(np.mean([c["alpha"] == ALPHAS[-1] for c in choices])),
                "C_edge_fraction": float(np.mean([c["C"] in (CS[0], CS[-1]) for c in choices]))}
    contrasts = {f"{a}_vs_{b}": paired_bootstrap(pp[a], pp[b]) for a, b in (
        ("H", "L"), ("A", "L"), ("HA", "L"), ("L", "P"), ("M", "P"), ("L", "M"),
        ("H", "S_H"), ("A", "S_A"), ("HA", "P"))}
    thr = frozen["useful_gain_threshold_relative"]

    def supported(arm, shuf):
        c, s = contrasts[f"{arm}_vs_L"], contrasts.get(f"{arm}_vs_{shuf}")
        return bool(-c["relative"] >= thr and c["ci95"][1] < 0 and (s is None or s["mean_diff"] < 0))
    decision = {"H1_history_supported": supported("H", "S_H"), "H2_actions_supported": supported("A", "S_A"),
                "HA_supported_vs_L": supported("HA", None), "threshold": thr, "underpowered": frozen["underpowered"]}
    # Behavioral checks
    hz = np.array([r["horizon"] for r in rows]); eP = np.mean([np.abs(np.array([r[f"y_{c}"] - r[f"x_{c}"] for r in rows])) for c in COMPS], 0)
    q = np.quantile(hz, [1 / 3, 2 / 3])
    checks = {"persistence_error_by_horizon_tercile": [float(eP[hz <= q[0]].mean()), float(eP[(hz > q[0]) & (hz <= q[1])].mean()), float(eP[hz > q[1]].mean())],
              "H_differs_from_L_fraction": float(np.mean([np.any(np.abs(arms["H"][0][c] - arms["L"][0][c]) > 1e-9) for c in COMPS])),
              "A_differs_from_L_fraction": float(np.mean([np.any(np.abs(arms["A"][0][c] - arms["L"][0][c]) > 1e-9) for c in COMPS]))}
    agg = {"experiment": "retry1-history-actions-mu", "git_head": git_head(), "threshold": frozen,
           "results": results, "contrasts": contrasts, "decision": decision, "behavioral_checks": checks,
           "rows": len(rows), "patients": len({r['patient'] for r in rows})}
    aggregate.parent.mkdir(parents=True, exist_ok=True)
    aggregate.write_text(json.dumps(agg, indent=1))
    private = {name: {c: preds[c].tolist() for c in COMPS} for name, (preds, _) in arms.items()}
    (work / "predictions.json").write_text(json.dumps(private))
    print(json.dumps({"decision": decision, "primary": {k: v["primary_mean_over_compartments"] for k, v in results.items()},
                      "contrasts": {k: (round(v["relative"], 4), [round(x, 4) for x in v["relative_ci95"]]) for k, v in contrasts.items()},
                      "checks": checks}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "mde", "score"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--released-missing", type=Path)
    ap.add_argument("--aggregate", type=Path, default=Path("docs/retry-1-history-actions/results_aggregate.json"))
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.work, a.released_missing)
    elif a.stage == "mde":
        stage_mde(a.work)
    else:
        stage_score(a.work, a.aggregate)


if __name__ == "__main__":
    main()
