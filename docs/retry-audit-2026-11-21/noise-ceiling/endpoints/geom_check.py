"""World-space agreement of DBT native CT1 mask vs HD-GLIO CT1_origspace / FLAIR_origspace masks, plus HDG CT1 vs FLAIR volumes.
Per-visit table goes to --scratch (patient IDs); aggregate JSON to --json."""
import re, gzip, json, zipfile, argparse, collections, numpy as np, nibabel as nib
from multiprocessing import Pool
ZIP = "/home/adithya/projects/world-model/data/autoseg/Imaging-v202211.zip"; _z = None
def _init():
    global _z; _z = zipfile.ZipFile(ZIP)
def rd(path):
    img = nib.Nifti1Image.from_bytes(gzip.decompress(_z.read(path)))
    return np.asarray(img.dataobj).round().astype(np.int8), img.affine
def cen(M, aff):
    idx = np.argwhere(M > 0)
    return (nib.affines.apply_affine(aff, idx).mean(0), len(idx)) if len(idx) else (None, 0)
def one(a):
    p, v = a; b = f"Imaging/{p}/{v}/"
    try:
        D, ad = rd(b + "DeepBraTumIA-segmentation/native/segmentation/ct1_seg_mask.nii.gz")
        Hc, ac = rd(b + "HD-GLIO-AUTO-segmentation/native/segmentation_CT1_origspace.nii.gz")
        Hf, af = rd(b + "HD-GLIO-AUTO-segmentation/native/segmentation_FLAIR_origspace.nii.gz")
    except KeyError: return None
    r = dict(patient=p, visit=v)
    cd, nd = cen(D, ad); cc, nc = cen(Hc, ac); cf, nf = cen(Hf, af)
    r.update(vd=nd * abs(np.linalg.det(ad[:3, :3])), vc=nc * abs(np.linalg.det(ac[:3, :3])), vf=nf * abs(np.linalg.det(af[:3, :3])))
    r.update(shape_d=D.shape, shape_c=Hc.shape, shape_f=Hf.shape, aff_c_eq_d=bool(np.allclose(ac, ad, atol=1e-3) and D.shape == Hc.shape))
    if cd is not None and cc is not None: r["dist_dbt_ct1"] = float(np.linalg.norm(cd - cc))
    if cd is not None and cf is not None: r["dist_dbt_flair"] = float(np.linalg.norm(cd - cf))
    if cc is not None and cf is not None: r["dist_ct1_flair"] = float(np.linalg.norm(cc - cf))
    return r
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scratch"); ap.add_argument("--json"); ap.add_argument("--max-patients", type=int, default=0)
    a = ap.parse_args()
    vis = collections.defaultdict(list)
    for n in zipfile.ZipFile(ZIP).namelist():
        m = re.match(r"Imaging/(Patient-\d+)/(week-\d+(?:-\d+)?)/$", n)
        if m: vis[m[1]].append(m[2])
    jobs = [(p, v) for p in sorted(vis)[: a.max_patients or None] for v in sorted(vis[p])]
    with Pool(7, initializer=_init) as pool: rows = [r for r in pool.map(one, jobs, chunksize=2) if r]
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(f"{a.scratch}/geom_check.csv", index=False)
    out = dict(n_visits=len(df))
    for k in ("dist_dbt_ct1", "dist_dbt_flair", "dist_ct1_flair"):
        x = df[k].dropna(); out[k] = dict(n=int(len(x)), median=float(x.median()), p90=float(x.quantile(.9)), frac_le_5mm=float((x <= 5).mean()), frac_le_20mm=float((x <= 20).mean()), frac_gt_40mm=float((x > 40).mean()))
    for t in ("c", "f"):
        out[f"hdg_{'ct1' if t=='c' else 'flair'}_grid_equals_dbt_native"] = float(df.aff_c_eq_d.mean()) if t == "c" else None
    both = df[(df.vc > 0) | (df.vf > 0)]
    lc, lf = np.log1p(both.vc / 1000), np.log1p(both.vf / 1000)
    out["hdg_ct1_vs_flair_whole_volume"] = dict(n=int(len(both)), median_abs_dlog1p_mL=float((lc - lf).abs().median()), max_abs_dlog1p_mL=float((lc - lf).abs().max()),
        frac_vol_within_1pct=float(((both.vc - both.vf).abs() <= 0.01 * both[["vc", "vf"]].max(axis=1)).mean()))
    json.dump(out, open(a.json, "w"), indent=1); print(json.dumps(out, indent=1))
