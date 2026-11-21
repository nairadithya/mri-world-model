"""MU segmentation-noise ceiling from MU reviewed masks vs HD-GLIO-AUTO.

Reads the private per-visit table from mu_noise_volumes.py and Retry 1's
private rows.json (consecutive triples). Uses each triple's current->target
pair, i.e. exactly the changes Retry 1 tried to predict. Writes a
patient-free aggregate.
"""
import argparse
import json
from pathlib import Path

import numpy as np

COMPS = ("enh", "whole")


def pu(values, pids):
    v, p = np.asarray(values, float), np.asarray(pids)
    return float(np.mean([v[p == q].mean() for q in np.unique(p)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    vis = {(r["patient"], r["visit"]): r for r in json.loads(a.visits.read_text())}
    rows = json.loads(a.rows.read_text())
    L = lambda x: np.log1p(x)
    agg = {"visits": len(vis), "patients": len({k[0] for k in vis})}
    for c in COMPS:
        mu = np.array([L(v[f"mu_{c}"]) for v in vis.values()]); hd = np.array([L(v[f"hdg_{c}"]) for v in vis.values()])
        D = mu - hd
        mad_sd = 1.4826 * np.median(np.abs(D - np.median(D)))
        dices = [v[f"dice_{c}"] for v in vis.values() if v[f"dice_{c}"] is not None]
        empty_disagree = np.mean([(v[f"mu_{c}"] == 0) != (v[f"hdg_{c}"] == 0) for v in vis.values()])
        pairs = [(r["patient"], r["visits"][1], r["visits"][2]) for r in rows
                 if (r["patient"], r["visits"][1]) in vis and (r["patient"], r["visits"][2]) in vis]
        pids = [p for p, _, _ in pairs]
        dmu = np.array([L(vis[(p, t)][f"mu_{c}"]) - L(vis[(p, s)][f"mu_{c}"]) for p, s, t in pairs])
        dhd = np.array([L(vis[(p, t)][f"hdg_{c}"]) - L(vis[(p, s)][f"hdg_{c}"]) for p, s, t in pairs])
        sd = float(D.std(ddof=1))
        # Pair-change noise SD: equal split between tools -> SD(D); all in MU -> SD(D)*sqrt(2).
        exp_abs = lambda s: s * np.sqrt(2 / np.pi)
        persistence = {"patient_uniform_mean": pu(np.abs(dmu), pids), "median": float(np.median(np.abs(dmu))),
                       "variance": float(dmu.var(ddof=1))}
        agg[c] = {
            "dice_median": float(np.median(dices)), "dice_n": len(dices),
            "bias_mu_minus_hdg": float(D.mean()), "sd_diff": sd, "robust_sd_diff": float(mad_sd),
            "emptiness_disagreement_fraction": float(empty_disagree),
            "pairs": len(pairs), "pair_patients": len(set(pids)),
            "mu_persistence_abs_change": persistence,
            "noise_sd_over_median_change": {"equal_split": sd / persistence["median"],
                                            "all_in_mu": sd * np.sqrt(2) / persistence["median"],
                                            "robust_equal_split": mad_sd / persistence["median"]},
            "expected_abs_noise_over_mean_change": {"equal_split": exp_abs(sd) / persistence["patient_uniform_mean"],
                                                    "all_in_mu": exp_abs(sd * np.sqrt(2)) / persistence["patient_uniform_mean"]},
            "noise_variance_share_of_change_variance": {"equal_split": sd ** 2 / persistence["variance"],
                                                        "all_in_mu": 2 * sd ** 2 / persistence["variance"]},
            "empirical_change_disagreement": {"patient_uniform_mean_abs": pu(np.abs(dmu - dhd), pids),
                                              "ratio_to_mu_change": pu(np.abs(dmu - dhd), pids) / persistence["patient_uniform_mean"]},
            "direction_agreement": float(np.mean(np.sign(dmu[np.abs(dmu) > 0.1]) == np.sign(dhd[np.abs(dmu) > 0.1]))),
        }
    cav = [v for v in vis.values() if v["mu_cavity"] > 0]
    agg["hdg_whole_inside_mu_cavity"] = {"visits_with_mu_cavity": len(cav),
                                         "median_ml": float(np.median([v["hdg_whole_in_mu_cavity_ml"] for v in cav])) if cav else None,
                                         "fraction_of_cavity_median": float(np.median([v["hdg_whole_in_mu_cavity_ml"] / v["mu_cavity"] for v in cav])) if cav else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(agg, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
