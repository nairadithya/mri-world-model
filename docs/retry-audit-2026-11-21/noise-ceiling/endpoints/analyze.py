"""Endpoint-level noise ceiling + MDE from extract.py output. Aggregate JSON has no patient IDs; tables go to scratch."""
import json, re, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--raw"); ap.add_argument("--scratch"); ap.add_argument("--json")
ap.add_argument("--reps", type=int, default=1000); ap.add_argument("--boot", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
raw = [r for r in json.load(open(a.raw)) if not r["missing"]]
def vk(v): m = re.match(r"week-(\d+)(?:-(\d+))?", v); return int(m[1]), int(m[2] or 0)
for r in raw: r["week"], r["sub"] = vk(r["visit"])
raw.sort(key=lambda r: (r["patient"], r["week"], r["sub"]))
pats = sorted({r["patient"] for r in raw})
out = dict(n_visits=len(raw), n_patients=len(pats))
rng = np.random.default_rng(a.seed)
l1p = np.log1p

def pairs_idx():
    P = []
    for i in range(len(raw) - 1):
        if raw[i]["patient"] == raw[i + 1]["patient"]: P.append((i, i + 1))
    return np.array(P)
PI = pairs_idx(); gap = np.array([raw[j]["week"] - raw[i]["week"] for i, j in PI]); ppat = np.array([raw[i]["patient"] for i, _ in PI])
out["n_pairs"] = int(len(PI)); out["n_patients_with_pairs"] = int(len(set(ppat)))

def pu(vals, pat, mask=None):
    """patient-uniform mean: per-patient mean over selected entries, then mean over patients with >=1."""
    df = pd.DataFrame(dict(v=vals, p=pat));
    if mask is not None: df = df[mask]
    g = df.groupby("p").v.mean(); return float(g.mean()) if len(g) else None, int(len(g))

# ---------------- Endpoint A ----------------
def comp_A():
    V = {}
    vd = np.array([r["vox_dbt"] for r in raw]); vh = np.array([r["vox_hdg"] for r in raw])
    nd = {k: np.array([r[f"n_dbt_{k}"] for r in raw]) for k in (1, 2, 3)}; nh = {k: np.array([r[f"n_hdg_{k}"] for r in raw]) for k in (1, 2)}
    V["enh"] = dict(nd=nd[1], nh=nh[2]); V["whole"] = dict(nd=nd[1] + nd[2] + nd[3], nh=nh[1] + nh[2])
    for c in V: V[c].update(md=V[c]["nd"] * vd, mh=V[c]["nh"] * vh)
    return V
VA = comp_A(); A = {}; tabs = {}
for c, d in VA.items():
    res = {}
    for unit, scale in (("mm3", 1.0), ("mL", 1000.0)):
        ld, lh = l1p(d["md"] / scale), l1p(d["mh"] / scale); dl = ld - lh
        pd_ = np.abs(ld[PI[:, 1]] - ld[PI[:, 0]]); ph = np.abs(lh[PI[:, 1]] - lh[PI[:, 0]])
        sd = float(dl.std(ddof=1)); mad = float(1.4826 * np.median(np.abs(dl - np.median(dl))))
        proxy = np.abs(dl[PI[:, 1]] - dl[PI[:, 0]]) / np.sqrt(2)
        pm, npat = pu(pd_, ppat)
        u = dict(visits_abs_disagree_median=float(np.median(np.abs(dl))), visits_abs_disagree_mean=float(np.abs(dl).mean()),
                 signed_mean_dbt_minus_hdg=float(dl.mean()), diff_sd=sd, diff_mad_sd=mad,
                 persist_dbt=dict(mean=float(pd_.mean()), median=float(np.median(pd_)), patient_uniform_mean=pm, n_patients=npat),
                 ratio_sd_mean=float(sd * np.sqrt(2 / np.pi) / pd_.mean()), ratio_sd_median=float(sd * .6745 / np.median(pd_)),
                 ratio_sd_patient_uniform_mean=float(sd * np.sqrt(2 / np.pi) / pm),
                 ratio_mad_median=float(mad * .6745 / np.median(pd_)),
                 proxy_noise_abs_pair_mean=float(proxy.mean()), ratio_proxy_mean=float(proxy.mean() / pd_.mean()),
                 ratio_proxy_patient_uniform=float(pu(proxy, ppat)[0] / pm),
                 ratio_sd_mean_gap_le12=float(sd * np.sqrt(2 / np.pi) / pd_[gap <= 12].mean()), ratio_sd_mean_gap_gt12=float(sd * np.sqrt(2 / np.pi) / pd_[gap > 12].mean()),
                 persist_dbt_gap0_pairs_share=float((gap == 0).mean()))
        res[unit] = u
        if unit == "mm3":
            sp = (d["nd"] < 100) | (d["nh"] < 100); both_empty = (d["nd"] == 0) & (d["nh"] == 0)
            e_dis = (d["nd"] == 0) != (d["nh"] == 0)
            tot = float((dl ** 2).sum())
            spk = dict(frac_visits_either_lt100vox=float(sp.mean()), frac_visits_both_empty=float(both_empty.mean()),
                       frac_visits_emptiness_disagree=float(e_dis.mean()),
                       share_of_sum_sq_disagreement_from_speck_visits=float((dl[sp & ~both_empty] ** 2).sum() / tot),
                       share_of_sum_sq_disagreement_from_emptiness_disagreement=float((dl[e_dis] ** 2).sum() / tot),
                       share_sumsq_from_visits_nonempty_both_ge100=float((dl[~sp] ** 2).sum() / tot))
            keep = ~(sp[PI[:, 0]] | sp[PI[:, 1]]); nonspk = ~sp
            dl2 = dl[nonspk]; sd2 = float(dl2.std(ddof=1)); p2 = pd_[keep]
            spk.update(n_pairs_no_speck=int(keep.sum()), diff_sd_excluding_speck_visits=sd2,
                       persist_mean_excluding_speck_pairs=float(p2.mean()), ratio_sd_mean_excluding_speck=float(sd2 * np.sqrt(2 / np.pi) / p2.mean()),
                       ratio_sd_mean_all_for_comparison=u["ratio_sd_mean"])
            res["speck_decomposition"] = spk
            # pair table to scratch
            tabs[c] = pd.DataFrame(dict(patient=ppat, gap=gap, persist_dbt=pd_, persist_hdg=ph, proxy=proxy))
    A[c] = res
out["endpoint_A"] = A
# visit-level A summary of mm3 specks: median whole volumes
for c in VA: out["endpoint_A"][c]["median_volume_mm3_dbt"] = float(np.median(VA[c]["md"])); out["endpoint_A"][c]["median_volume_mm3_hdg"] = float(np.median(VA[c]["mh"]))
# ---------------- Endpoint B ----------------
def oct_arr(key, labs):
    return np.stack([np.sum([np.array(r[f"oct_{key}_{l}"], float) for l in labs], 0) for r in raw])  # (V,8) voxel counts == mm3 (1mm atlas)
assert all(abs(r["atlas_vox_mm3"] - 1) < 1e-3 for r in raw)
YB = {}
for c, (dl_, hl_) in dict(enh=((1,), (2,)), whole=((1, 2, 3), (1, 2))).items():
    YB[c] = (l1p(oct_arr("dbt_atlas", dl_) / 1000), l1p(oct_arr("hdg_atlas", hl_) / 1000), oct_arr("dbt_atlas", dl_), oct_arr("hdg_atlas", hl_))
def B_block(c):
    yd, yh, cd, ch = YB[c]; dl = yd - yh                       # (V,8)
    y0, y1 = yd[PI[:, 0]], yd[PI[:, 1]]; d0, d1 = dl[PI[:, 0]], dl[PI[:, 1]]
    pers = np.abs(y1 - y0); proxy = np.abs(d1 - d0) / np.sqrt(2); scan = np.abs(d1)
    cls = dict(all=np.ones_like(pers, bool), empty_both_dbt=(cd[PI[:, 0]] == 0) & (cd[PI[:, 1]] == 0),
               nonempty_dbt=~((cd[PI[:, 0]] == 0) & (cd[PI[:, 1]] == 0)), changed_gt0p1=pers > 0.1)
    cls["empty_both_dbt_and_hdg"] = cls["empty_both_dbt"] & (ch[PI[:, 0]] == 0) & (ch[PI[:, 1]] == 0)
    cls["empty_both_dbt_but_hdg_nonempty"] = cls["empty_both_dbt"] & ~cls["empty_both_dbt_and_hdg"]
    res = {}
    pp = np.repeat(ppat[:, None], 8, 1)
    for k, m in cls.items():
        P, n1 = pu(pers.ravel(), pp.ravel(), m.ravel()); N, _ = pu(proxy.ravel(), pp.ravel(), m.ravel()); S, _ = pu(scan.ravel(), pp.ravel(), m.ravel())
        res[k] = dict(frac_cells=float(m.mean()), n_patients=n1, persistence_abs_dbt_pu=P, intersegmenter_abs_scan_pu=S, pair_noise_proxy_pu=N,
                      ratio_proxy_over_persistence=(N / P if P else None), ratio_scan_disagree_over_persistence=(S / P if P else None))
    # SD-based ratio (as in A) on all cells
    sd = float(dl.std(ddof=1)); res["sd_based_ratio_all_cells_pu"] = float(sd * np.sqrt(2 / np.pi) / pu(pers.ravel(), pp.ravel())[0])
    res["median_abs_disagree_visit_cells_all"] = float(np.median(np.abs(dl))); res["frac_visit_cells_emptiness_disagree"] = float(((cd == 0) != (ch == 0)).mean())
    res["frac_visit_cells_both_empty"] = float(((cd == 0) & (ch == 0)).mean())
    return res
out["endpoint_B"] = {c: B_block(c) for c in YB}
dices = np.array([r["dice_atlas_dbt_vs_hdg_whole"] for r in raw]); fl = np.array([r["dice_resample_floor_whole"] for r in raw])
d1 = np.array([r["dice_atlas_dbt_vs_hdg_enh"] for r in raw], float)
out["atlas_alignment"] = dict(dice_whole_dbt_atlas_vs_hdg_flair_warped=dict(median=float(np.median(dices)), mean=float(dices.mean()), frac_ge_0p5=float((dices >= .5).mean())),
    dice_enh_dbt_atlas_vs_hdg_flair_warped_nonempty_median=float(np.nanmedian(d1)), resample_floor_dbt_flair_vs_atlas_whole=dict(n=int(np.isfinite(fl).sum()), median=float(np.nanmedian(fl)), min=float(np.nanmin(fl))),
    hdg_atlas_vs_native_volume_ratio_median=float(np.median([r["hdg_atlas_vox_total"] / max(1, r["hdg_native_vox_total"]) for r in raw])))
# ---------------- MDE ----------------
def pair_arrays(kind):
    if kind == "A":
        y0 = np.stack([l1p(VA[c]["md"] / 1000)[PI[:, 0]] for c in VA], 1); y1 = np.stack([l1p(VA[c]["md"] / 1000)[PI[:, 1]] for c in VA], 1)
        d1 = np.stack([(l1p(VA[c]["md"] / 1000) - l1p(VA[c]["mh"] / 1000))[PI[:, 1]] for c in VA], 1)
    else:
        y0 = np.concatenate([YB[c][0][PI[:, 0]] for c in YB], 1); y1 = np.concatenate([YB[c][0][PI[:, 1]] for c in YB], 1)
        d1 = np.concatenate([(YB[c][0] - YB[c][1])[PI[:, 1]] for c in YB], 1)
    return y0, y1, d1
LAM = np.linspace(0, 1, 21); COH = {"R61_8pat_30pairs": (8, 30), "R62_18pat_33triples": (18, 33), "R35_26pat_117pairs": (26, 117)}
def mde(kind, w, mode):
    """mode: det = model error shrinks smoothly by lambda in every pair (optimistic, no model-specific variance);
    pair = in each pair the model is perfect-info with prob lambda else persistence (pessimistic heterogeneity);
    patient = same but drawn per patient (most pessimistic)."""
    y0, y1, d1 = pair_arrays(kind)
    eP = np.abs(y1 - y0).mean(1); e1 = np.abs(w * d1).mean(1); g = eP - e1           # gain of the perfect-info model per pair
    Edet = np.stack([np.abs((1 - l) * (y0 - y1) - l * w * d1).mean(1) for l in LAM], 1)
    up = {p: np.where(ppat == p)[0] for p in set(ppat)}; pl = sorted(up)
    popP = pu(eP, ppat)[0]; ceil = 1 - pu(e1, ppat)[0] / popP
    r_true = np.array([1 - pu(Edet[:, i], ppat)[0] / popP for i in range(len(LAM))]) if mode == "det" else LAM * ceil
    res = dict(w=w, mode=mode, ceiling_relative_improvement=float(ceil), r_by_lambda=[float(x) for x in r_true], persistence_MAE_pu=popP, perfect_info_MAE_pu=pu(e1, ppat)[0], cohorts={})
    for name, (npat, npair) in COH.items():
        k = max(1, int(round(npair / npat))); pw = np.zeros(len(LAM))
        for rep in range(a.reps):
            sel = rng.choice(pl, npat, replace=True); D = np.zeros((npat, len(LAM)))
            for ii, p in enumerate(sel):
                ix = rng.choice(up[p], k, replace=True)
                if mode == "det": D[ii] = (Edet[ix] - Edet[ix][:, :1]).mean(0)
                elif mode == "pair": D[ii] = -((rng.random((k, len(LAM))) < LAM) * g[ix][:, None]).mean(0)
                else: D[ii] = -((rng.random(len(LAM)) < LAM) * g[ix].mean())
            bi = rng.integers(0, npat, (a.boot, npat)); bm = D[bi].mean(1)
            pw += (np.quantile(bm, 0.9875, axis=0) < 0)
        pw /= a.reps; ok = np.where(pw >= .8)[0]
        if len(ok):
            j = ok[0]; mdev = float(r_true[j] if j == 0 else np.interp(.8, [pw[j - 1], pw[j]], [r_true[j - 1], r_true[j]]))
        else: mdev = None
        res["cohorts"][name] = dict(n_patients=npat, pairs_per_patient_drawn=k, power_by_lambda=[float(x) for x in pw], MDE_relative_improvement_80pct_power=mdev,
                                    detectable_even_by_perfect_info=bool(len(ok)))
    return res
out["MDE"] = {}
for kind in ("A", "B"):
    # equal independent tool noise: DBT's own error has SD sd(disagreement)/sqrt(2), so w = 1/sqrt(2) (the earlier
    # w = 0.5 is the conditional mean E[e_DBT | d] = d/2, whose spread understates the truth noise; correction 2026-12-01)
    out["MDE"][kind] = {f"w{wn}_{m}": mde(kind, w, m) for wn, w in (("0.707", 2 ** -0.5), ("1.0", 1.0)) for m in ("det", "pair", "patient")}
    print(kind, "MDE done", flush=True)
out["MDE_assumptions"] = ("Truth x = observed DBT y minus w*(DBT-HDG disagreement); w=1/sqrt(2) (equal independent tool noise: matches the SD of DBT's own error) or 1.0 (all disagreement is DBT noise). "
    "Three model-variance modes (see mde docstring). det: Model(lambda) = y0 + lambda*(x1_hat - y0): lambda=0 persistence, 1 perfect-information. Error scored vs observed noisy y1. Cells: A = enh+whole log1p(mm3/1000); B = 8 octants x {enh, whole}. "
    "Patients drawn with replacement from the LUMIERE pool, pairs per patient resampled to the cohort pair total, paired patient bootstrap, one-sided test upper adjusted quantile 0.9875 < 0. Approximate bound only.")
json.dump(out, open(a.json, "w"), indent=1, default=float)
for k, v in tabs.items(): v.to_csv(f"{a.scratch}/pairs_A_{k}.csv", index=False)
pd.DataFrame([{k: r[k] for k in ("patient", "visit", "week", "sub", "n_dbt_1", "n_dbt_2", "n_dbt_3", "n_hdg_1", "n_hdg_2", "dice_atlas_dbt_vs_hdg_whole")} for r in raw]).to_csv(f"{a.scratch}/visits.csv", index=False)
print("done")
