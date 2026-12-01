"""Proxy noise ceiling: DeepBraTumIA vs HD-GLIO-AUTO on LUMIERE (CT1-space native segs, read straight from the zip)."""
import sys, io, re, json, zipfile, argparse, collections
import numpy as np, nibabel as nib

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default="/home/adithya/projects/world-model/data/autoseg/Imaging-v202211.zip")
ap.add_argument("--scratch", required=True)
ap.add_argument("--json", required=True)
ap.add_argument("--max-patients", type=int, default=0)
ap.add_argument("--space", default="CT1")
a = ap.parse_args()
S = a.space
z = zipfile.ZipFile(a.zip)
names = set(z.namelist())
dbt_t = "Imaging/{p}/{v}/DeepBraTumIA-segmentation/native/segmentation/%s_seg_mask.nii.gz" % S.lower()
hdg_t = "Imaging/{p}/{v}/HD-GLIO-AUTO-segmentation/native/segmentation_%s_origspace.nii.gz" % S
visits = collections.defaultdict(list)
for n in names:
    m = re.match(r"Imaging/(Patient-\d+)/(week-\d+(?:-\d+)?)/$", n)
    if m: visits[m[1]].append(m[2])
def vkey(v):
    m = re.match(r"week-(\d+)(?:-(\d+))?", v); return (int(m[1]), int(m[2] or 0))
pats = sorted(visits)
if a.max_patients: pats = pats[:a.max_patients]

def read(path):
    import gzip
    img = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(path)))
    return np.asarray(img.dataobj).round().astype(np.int16), img.affine

rows = []; overlap = np.zeros((4, 4), np.int64)  # [hdg label, dbt label]
problems = []
for p in pats:
    for v in sorted(visits[p], key=vkey):
        d, h = dbt_t.format(p=p, v=v), hdg_t.format(p=p, v=v)
        if d not in names or h not in names:
            problems.append((p, v, "missing", d in names, h in names)); continue
        D, ad = read(d); H, ah = read(h)
        resampled = False
        D0, vox_d = D, abs(np.linalg.det(ad[:3, :3]))
        if D.shape != H.shape or not np.allclose(ad, ah, atol=1e-3):
            resampled = True
            from scipy.ndimage import affine_transform
            M = np.linalg.inv(ah) @ ad  # DBT vox -> HDG vox ; need HDG vox -> DBT vox
            M = np.linalg.inv(ad) @ ah
            D = affine_transform(D, M[:3, :3], M[:3, 3], output_shape=H.shape, order=0).astype(np.int16)
            ad = ah
        vox = abs(np.linalg.det(ah[:3, :3]))
        for hl in range(4):
            for dl in range(4):
                overlap[hl, dl] += int(((H == hl) & (D == dl)).sum()) if hl < 4 and dl < 4 else 0
        r = dict(patient=p, visit=v, week=vkey(v)[0], sub=vkey(v)[1], resampled=resampled,
                 labels_d=sorted(set(np.unique(D).tolist())), labels_h=sorted(set(np.unique(H).tolist())))
        masks = {"enh": (D == 1, H == 2), "whole": (D > 0, H > 0)}
        for c, (md, mh) in masks.items():
            r[f"vd_{c}"] = {"enh": (D0 == 1), "whole": (D0 > 0)}[c].sum() * vox_d / 1000.0; r[f"vh_{c}"] = mh.sum() * vox / 1000.0
            tot = md.sum() + mh.sum()
            r[f"dice_{c}"] = (2 * (md & mh).sum() / tot) if tot else np.nan
        rows.append(r)
print("visits with both:", len(rows), "problems:", len(problems), file=sys.stderr)
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(f"{a.scratch}/visits.csv", index=False)
pd.DataFrame(problems).to_csv(f"{a.scratch}/problems.csv", index=False)
np.savetxt(f"{a.scratch}/label_overlap_hdg_rows_dbt_cols.txt", overlap, fmt="%d")

out = dict(space=S, n_patients=int(df.patient.nunique()), n_visits=len(df), n_problems=len(problems),
           n_resampled=int(df.resampled.sum()),
           label_overlap_hdg_rows_dbt_cols=overlap.tolist(), compartments={})
def agg(x): x = np.asarray(x, float); return dict(median=float(np.median(x)), mean=float(np.mean(x)), n=int(len(x))) if len(x) else None
for c in ("enh", "whole"):
    df[f"ld_{c}"] = np.log1p(df[f"vd_{c}"]); df[f"lh_{c}"] = np.log1p(df[f"vh_{c}"])
    df[f"dis_{c}"] = df[f"ld_{c}"] - df[f"lh_{c}"]
    res = dict(inter_abs=agg(df[f"dis_{c}"].abs()), dice_all=agg(df[f"dice_{c}"].dropna()),
               dice_both_nonempty=agg(df[f"dice_{c}"][(df[f"vd_{c}"] > 0) & (df[f"vh_{c}"] > 0)].dropna()),
               signed_mean_dbt_minus_hdg=float(df[f"dis_{c}"].mean()),
               frac_empty_disagree=float(((df[f"vd_{c}"] == 0) != (df[f"vh_{c}"] == 0)).mean()))
    sd = float(df[f"dis_{c}"].std(ddof=1)); sig = sd / np.sqrt(2)   # per-scan noise SD
    # robust variant: centred (removes constant bias) already in SD; also MAD-based
    mad = float(1.4826 * np.median(np.abs(df[f"dis_{c}"] - df[f"dis_{c}"].median()))); sig_mad = mad / np.sqrt(2)
    res.update(diff_sd=sd, per_scan_noise_sd=sig, pair_change_noise_sd=sig * np.sqrt(2),
               diff_mad_sd=mad, pair_change_noise_sd_mad=sig_mad * np.sqrt(2))
    # consecutive pairs
    pr = []
    for p, g in df.groupby("patient"):
        g = g.sort_values(["week", "sub"]).reset_index(drop=True)
        for i in range(len(g) - 1):
            a_, b_ = g.iloc[i], g.iloc[i + 1]
            pr.append(dict(patient=p, v0=a_.visit, v1=b_.visit, gap=int(b_.week - a_.week),
                           d_dbt=abs(b_[f"ld_{c}"] - a_[f"ld_{c}"]), d_hdg=abs(b_[f"lh_{c}"] - a_[f"lh_{c}"]),
                           s_dbt=b_[f"ld_{c}"] - a_[f"ld_{c}"], s_hdg=b_[f"lh_{c}"] - a_[f"lh_{c}"],
                           e0d=a_[f"vd_{c}"] == 0, e1d=b_[f"vd_{c}"] == 0, e0h=a_[f"vh_{c}"] == 0, e1h=b_[f"vh_{c}"] == 0))
    P = pd.DataFrame(pr); P.to_csv(f"{a.scratch}/pairs_{c}.csv", index=False)
    res["n_pairs"] = len(P)
    # noise |Δ|: for Gaussian diff with SD s, E|N|=s*sqrt(2/pi), median=0.6745 s
    s = res["pair_change_noise_sd"]; sm = res["pair_change_noise_sd_mad"]
    def block(Q, tag):
        o = {}
        for seg in ("dbt", "hdg"):
            x = Q[f"d_{seg}"]
            o[f"persist_{seg}"] = agg(x)
            o[f"ratio_{seg}_median"] = float(s * 0.6745 / np.median(x)) if len(x) else None
            o[f"ratio_{seg}_mean"] = float(s * np.sqrt(2 / np.pi) / np.mean(x)) if len(x) else None
            o[f"ratio_{seg}_median_mad"] = float(sm * 0.6745 / np.median(x)) if len(x) else None
            # patient-uniform
            pm = Q.groupby("patient")[f"d_{seg}"].mean()
            pmed = Q.groupby("patient")[f"d_{seg}"].median()
            o[f"patient_uniform_{seg}"] = dict(mean_of_patient_means=float(pm.mean()), median_of_patient_medians=float(pmed.median()), n_patients=int(len(pm)))
            o[f"ratio_{seg}_patient_uniform_mean"] = float(s * np.sqrt(2 / np.pi) / pm.mean()) if len(pm) else None
            o[f"ratio_{seg}_patient_uniform_median"] = float(s * 0.6745 / pmed.median()) if len(pmed) else None
        # empirical: how often does swapping segmenter change |Δ| ; |d_dbt - d_hdg| vs persistence
        o["empirical_abs_diff_between_segmenter_deltas"] = agg((Q.d_dbt - Q.d_hdg).abs())   # ||a|-|b||: ignores sign flips
        # signed version (added 2026-12-01): a pair where the tools disagree on the direction of change counts fully
        o["empirical_abs_diff_between_signed_segmenter_deltas"] = agg((Q.s_dbt - Q.s_hdg).abs())
        # appear/disappear
        for seg, (e0, e1, o0, o1) in dict(dbt=("e0d", "e1d", "e0h", "e1h"), hdg=("e0h", "e1h", "e0d", "e1d")).items():
            ev = Q[(Q[e0] != Q[e1])]
            dis = ev[(ev[e0] != ev[o0]) | (ev[e1] != ev[o1])]
            o[f"appear_disappear_{seg}"] = dict(events=int(len(ev)), other_disagrees_on_emptiness=int(len(dis)),
                                                  frac=float(len(dis) / len(ev)) if len(ev) else None)
        o["n_pairs"] = int(len(Q)); return o
    res["pairs_all"] = block(P, "all")
    res["pairs_gap_le12"] = block(P[P.gap <= 12], "le12")
    res["pairs_gap_gt12"] = block(P[P.gap > 12], "gt12")
    res["pairs_excl_same_week"] = block(P[P.gap > 0], "nosame")
    out["compartments"][c] = res
json.dump(out, open(a.json, "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:6000])
