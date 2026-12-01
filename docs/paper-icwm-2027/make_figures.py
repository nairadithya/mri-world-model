"""Figures for the ICWM 2027 draft, generated only from committed patient-free JSON aggregates.

Run from the repository root: python3 docs/paper-icwm-2027/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

R3 = Path("docs/retry-3-jepa-world-model")
OUT = Path("docs/paper-icwm-2027/figures")
INK, MUTED, ACCENT, GOOD, BAD = "#222222", "#8a8a8a", "#2f5d8a", "#3d7d4a", "#a04040"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def load(name):
    return json.loads((R3 / name).read_text())


def pu(d, arm):
    return d["results"][arm]["patient_uniform_auroc"]


def ladder():
    a14 = load("real_linear_oracle_history_a14de.json"); a14c = load("mu_block_noise_a14c.json")
    a18b = load("real_pool_attribution_a18b.json"); a20 = load("real_pair_endpoint_a20.json"); a23 = load("real_pair_image_a23.json")
    ceil = a14c["auroc_ceiling_hdglio_next_on_mu_labels"]["all"]
    block = [("Geometry (G)", pu(a14, "G"), None), ("Current scan, linear (C)", pu(a14, "C"), None),
             ("C + linear history (CH)", pu(a14, "CH"), None), ("Network, no history (PC, pooled)", pu(a18b, "PC_pool"), None),
             ("Network + history, treatment (PW, pooled)", pu(a18b, "PW_pool"), None),
             ("True next-scan tokens (Oracle)", pu(a14, "Oracle"), None),
             ("Label ceiling (second segmenter)", ceil["patient_uniform_auroc"], ceil["ci95"])]
    r20 = a20["results"]; ck = a20["measurement_check"]
    pair = [("Interval only (I)", r20["I"]["auroc"], r20["I"]["ci95"]), ("Current state (S)", r20["S"]["auroc"], r20["S"]["ci95"]),
            ("S + previous growth (SH)", r20["SH"]["auroc"], r20["SH"]["ci95"]), ("S + treatment (ST)", r20["ST"]["auroc"], r20["ST"]["ci95"]),
            ("S, inner-validated fit (S′)", a23["results"]["S"]["auroc"], a23["results"]["S"]["ci95"]),
            ("S′ + image tokens (SI)", a23["results"]["SI"]["auroc"], a23["results"]["SI"]["ci95"]),
            ("Summed block model (ΣPW)", r20["sumPW"]["auroc"], r20["sumPW"]["ci95"]),
            ("Label ceiling (second segmenter; no interval)", ck["by_k"][str(ck["chosen_k"])]["ceiling_auroc_hdglio_count"], None)]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.6))
    for ax, rows, title, lim in ((axes[0], block, "(a) Block endpoint: where (patient-uniform)", (0.79, 0.93)),
                                 (axes[1], pair, "(b) Pair endpoint: whether (across pairs)", (0.45, 1.0))):
        for i, (name, v, ci) in enumerate(rows[::-1]):
            col = MUTED if "ceiling" in name or "Oracle" in name else ACCENT
            if ci:
                ax.plot(ci, [i, i], color=col, lw=1.0)
            ax.plot(v, i, "o", color=col, ms=4)
            x_lab = (ci[1] if ci else v) + 0.004 * (lim[1] - lim[0]) / 0.14
            ax.text(x_lab, i, f"{v:.3f}", ha="left", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
        ax.set_xlim(*lim); ax.set_title(title, fontsize=8); ax.tick_params(axis="y", length=0); ax.set_xlabel("AUROC", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_ladder.pdf"); fig.savefig(OUT / "fig_ladder.png", dpi=200); plt.close(fig)


def contrasts():
    a14 = load("real_linear_oracle_history_a14de.json"); a18 = load("real_pool_stage2_a18.json"); a18b = load("real_pool_attribution_a18b.json")
    a19 = load("real_treatment_a19.json")["part_b_linear_treatment"]; a21 = load("real_cavity_a21.json")
    a20 = load("real_pair_endpoint_a20.json"); a22 = load("real_pair_replication_a22.json")["cohorts"]; a23 = load("real_pair_image_a23.json")
    block = [("C − G (current scan)", a14["contrasts"]["C_vs_G"]), ("PW − C (pooled)", a18b["contrasts"]["PW_pool_vs_C_pool"]),
             ("PC − C (network readout)", a18b["contrasts"]["PC_pool_vs_C_pool"]),
             ("PW − PC (history, treatment)", a18b["contrasts"]["PW_pool_vs_PC_pool"]),
             ("J2 − C (latent world model)", a18["contrasts"]["J2_pool_vs_C_pool"]),
             ("C + treatment × distance − C", a19["contrasts"]["CAX_vs_C"]), ("C + cavity − C", a21["contrasts"]["CK_vs_C"])]
    pair = [("SH − S, MU", a20["contrasts"]["SH_vs_S"]), ("SH − S, LUMIERE (refit)", a22["lumiere"]["within_cohort"]["contrasts"]["SH_vs_S"]),
            ("SH − S, SAILOR (refit)", a22["sailor"]["within_cohort"]["contrasts"]["SH_vs_S"]),
            ("ST − S (treatment)", a20["contrasts"]["ST_vs_S"]), ("SI − S′ (image tokens)", a23["contrasts"]["SI_vs_S"]),
            ("S + ΣPW − S (block world model)", a20["contrasts"]["S+sumPW_vs_S"])]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.8), gridspec_kw={"height_ratios": [len(block), len(pair)]})
    for ax, rows, bar, title in ((axes[0], block, 0.02, "(a) Block endpoint"), (axes[1], pair, 0.05, "(b) Pair endpoint")):
        ax.axvline(0, color=MUTED, lw=0.6); ax.axvline(bar, color=GOOD, lw=0.6, ls="--")
        ax.text(bar, len(rows) - 0.35, "useful gain", color=GOOD, fontsize=6.5, ha="left")
        for i, (name, c) in enumerate(rows[::-1]):
            lo, hi = c["ci95"]; col = ACCENT if lo > 0 else (BAD if hi < 0 else INK)
            ax.plot([lo, hi], [i, i], color=col, lw=1.0); ax.plot(c["mean_diff"], i, "o", color=col, ms=3.5)
            ax.plot([c["mde"]] * 2, [i - 0.25, i + 0.25], color=MUTED, lw=0.8)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]]); ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
        ax.set_title(title, fontsize=8, loc="left"); ax.set_xlabel("AUROC difference (95% CI); grey tick = detection limit", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_contrasts.pdf"); fig.savefig(OUT / "fig_contrasts.png", dpi=200); plt.close(fig)


def control():
    a14a = load("control_v2_prob_wm_a14a.json"); a14b = load("control_v2_learning_curve_a14b.json")
    a15 = load("control_v2_learner_fixes_a15.json")["confirmation"]; a16 = load("control_v2_j2_fixed_a16.json")["confirmation"]
    rows = [("Geometry (G)", pu(a14a, "G")), ("Current scan + action, linear (CA)", pu(a14a, "CA")),
            ("PW, original learner, 232 pairs (first run)", pu(a14a, "PW")), ("PW, fixed learner, 232 pairs", a15["results"]["PW"]["patient_uniform_auroc"]),
            ("J2 latent model, readout, 232 pairs", a16["results"]["J2"]["patient_uniform_auroc"]),
            ("J2 latent model, change magnitude, 232 pairs", a16["results"]["J2mag"]["patient_uniform_auroc"]),
            ("PW, original learner, 232 pairs (curve run)", pu(a14b, "PW_1")),
            ("PW, original learner, 1,160 pairs", pu(a14b, "PW_5")), ("PW, original learner, 2,320 pairs", pu(a14b, "PW_10")),
            ("True next-scan tokens (Oracle)", pu(a14a, "Oracle"))]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ca = pu(a14a, "CA"); g = pu(a14a, "G"); half = g + 0.5 * (pu(a14a, "Oracle") - g)
    ax.axvline(ca, color=MUTED, lw=0.6, ls=":"); ax.axvline(ca + 0.10, color=GOOD, lw=0.6, ls="--"); ax.axvline(half, color=GOOD, lw=0.6, ls=":")
    ax.text(ca + 0.10, len(rows) - 0.4, "CA + 0.10", color=GOOD, fontsize=6.5); ax.text(half, len(rows) - 0.4, "half oracle gain", color=GOOD, fontsize=6.5, ha="right")
    for i, (name, v) in enumerate(rows[::-1]):
        col = MUTED if name.startswith(("Geometry", "Current", "True")) else ACCENT
        ax.plot(v, i, "o", color=col, ms=4); ax.text(v + 0.01, i - 0.1, f"{v:.3f}", fontsize=6.5, va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.5, 1.06); ax.set_xlabel("Patient-uniform AUROC, control fold 4", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_control.pdf"); fig.savefig(OUT / "fig_control.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ladder(); contrasts(); control()
    print("figures written to", OUT)
