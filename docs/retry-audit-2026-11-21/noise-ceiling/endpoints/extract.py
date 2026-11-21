"""Per-visit extraction for the endpoint-level noise ceiling (LUMIERE; DBT vs HD-GLIO-AUTO).

Reads masks in memory from the autoseg zip. Writes per-visit tables to --scratch only.

HD-GLIO CT1_origspace headers are mislocated in world space (see geom_check.py); FLAIR_origspace is used, mapped by affine.
Endpoint A inputs : native-grid voxel counts + voxel mm3 per tool (orientation invariant).
Endpoint B inputs : octant counts on the MNI152 1 mm atlas grid (182x218x182), the grid of the DBT
                    atlas masks (the R60 source masks). HD-GLIO-AUTO has no atlas-space output, so its FLAIR-origspace
                    native mask is warped to the atlas grid with DBT's own native->atlas rigid transform
                    (DeepBraTumIA-segmentation/native/transformation/flair.tfm, ITK LPS, forward = native->atlas;
                    validated empirically: it reproduces the DBT atlas mask from the DBT native mask).
Octants follow src/preprocessing/regional_targets.py: boundary at shape/2-0.5 in reference voxel coords,
x-major/z-minor order. Atlas grid voxels are 1 mm so volume_mm3 == voxel count.
"""
import re, gzip, json, zipfile, argparse, collections, itertools
import numpy as np, nibabel as nib
from multiprocessing import Pool

ZIP = "/home/adithya/projects/world-model/data/autoseg/Imaging-v202211.zip"
_z = None
def _init():
    global _z
    _z = None
def Z():
    global _z
    if _z is None: _z = zipfile.ZipFile(ZIP)
    return _z
def rd(path):
    img = nib.Nifti1Image.from_bytes(gzip.decompress(Z().read(path)))
    return np.asarray(img.dataobj).round().astype(np.int8), img.affine
def tfm(path):
    s = Z().read(path).decode()
    P = [float(x) for x in re.search(r"\nParameters: (.*)", s)[1].split()]
    F = [float(x) for x in re.search(r"FixedParameters: (.*)", s)[1].split()]
    return np.array(P[:9]).reshape(3, 3), np.array(P[9:]), np.array(F)
LPS = np.diag([-1., -1., 1.])

def octants(vals_by_label, shape):
    """vals: dict name -> (N,3) atlas voxel-index coordinates of foreground; returns (8,) counts, outside."""
    out = {}
    half = np.array(shape) / 2 - 0.5
    for k, idx in vals_by_label.items():
        inside = ((idx >= -0.5) & (idx < np.array(shape) - 0.5)).all(1)
        h = (idx[inside] >= half).astype(np.int64) @ np.array([4, 2, 1])
        out[k] = (np.bincount(h, minlength=8), int((~inside).sum()))
    return out

def warp_to_atlas(M, Maff, A, t, c, atlas_aff, atlas_shape, chunk=24):
    """Reverse-map each atlas voxel centre to the source mask (nearest). Returns int8 volume in atlas grid."""
    out = np.zeros(atlas_shape, np.int8)
    Ainv = np.linalg.inv(A); inv_aff = np.linalg.inv(Maff)
    ii, jj, kk = np.meshgrid(np.arange(atlas_shape[1]), np.arange(atlas_shape[2]), indexing="ij")[0:1] + [None]  # placeholder
    return out

def warp(M, Maff, A, t, c, atlas_aff, atlas_shape):
    out = np.zeros(atlas_shape, np.int8)
    Ainv = np.linalg.inv(A); inv_aff = np.linalg.inv(Maff)
    jj, kk = np.meshgrid(np.arange(atlas_shape[1]), np.arange(atlas_shape[2]), indexing="ij")
    jk = np.stack([jj.ravel(), kk.ravel()], 1).astype(float)
    for i0 in range(0, atlas_shape[0], 16):
        ii = np.arange(i0, min(i0 + 16, atlas_shape[0]))
        g = np.concatenate([np.concatenate([np.full((len(jk), 1), i), jk], 1) for i in ii])
        ras = nib.affines.apply_affine(atlas_aff, g)
        lps = ras @ LPS.T
        nat_lps = (Ainv @ (lps - c - t).T).T + c
        nat = nat_lps @ LPS.T
        v = np.rint(nib.affines.apply_affine(inv_aff, nat)).astype(int)
        ok = ((v >= 0) & (v < np.array(M.shape))).all(1)
        vals = np.zeros(len(g), np.int8)
        vals[ok] = M[v[ok, 0], v[ok, 1], v[ok, 2]]
        out[ii[0]:ii[-1] + 1] = vals.reshape(len(ii), atlas_shape[1], atlas_shape[2])
    return out

def one_visit(args):
    p, v = args
    b = f"Imaging/{p}/{v}/"
    names = Z().namelist() if False else None
    try:
        D, ad = rd(b + "DeepBraTumIA-segmentation/native/segmentation/ct1_seg_mask.nii.gz")
        H, ah = rd(b + "HD-GLIO-AUTO-segmentation/native/segmentation_FLAIR_origspace.nii.gz")
        S, asx = rd(b + "DeepBraTumIA-segmentation/atlas/segmentation/seg_mask.nii.gz")
        A, t, c = tfm(b + "DeepBraTumIA-segmentation/native/transformation/flair.tfm")
    except KeyError as e:
        return dict(patient=p, visit=v, missing=str(e))
    r = dict(patient=p, visit=v, missing="")
    vd, vh = abs(np.linalg.det(ad[:3, :3])), abs(np.linalg.det(ah[:3, :3]))
    r.update(vox_dbt=vd, vox_hdg=vh, shape_dbt=list(D.shape), shape_hdg=list(H.shape))
    for lab in (1, 2, 3): r[f"n_dbt_{lab}"] = int((D == lab).sum())
    for lab in (1, 2): r[f"n_hdg_{lab}"] = int((H == lab).sum())
    r["labels_dbt"] = sorted(np.unique(D).tolist()); r["labels_hdg"] = sorted(np.unique(H).tolist())
    # header-derived mapping HDG vox -> DBT vox is an exact signed permutation?
    Mm = np.linalg.inv(ad) @ ah; lin = np.round(Mm[:3, :3])
    r["hdr_map_exact"] = bool(np.allclose(Mm[:3, :3], lin, atol=0.05) and np.allclose(abs(lin).sum(0), 1)
                              and np.allclose(abs(lin).sum(1), 1) and np.allclose(Mm[:3, 3], np.round(Mm[:3, 3]), atol=0.2))
    # aligned whole Dice native (HDG nonzero voxels mapped to DBT grid)
    hv = np.argwhere(H > 0)
    if len(hv):
        m = np.rint(nib.affines.apply_affine(Mm, hv)).astype(int)
        ok = ((m >= 0) & (m < np.array(D.shape))).all(1)
        Hd = np.zeros(D.shape, bool); Hd[tuple(m[ok].T)] = True
        r["dice_native_whole_hdrmap"] = float(2 * ((D > 0) & Hd).sum() / max(1, (D > 0).sum() + Hd.sum()))
    else: r["dice_native_whole_hdrmap"] = float("nan")
    # --- atlas grid
    ashape = S.shape; r["atlas_shape"] = list(ashape); r["atlas_vox_mm3"] = abs(np.linalg.det(asx[:3, :3]))
    for lab in (1, 2, 3):
        idx = np.argwhere(S == lab); o = octants({"x": idx}, ashape)["x"]
        r[f"oct_dbt_atlas_{lab}"] = o[0].tolist(); r[f"outside_dbt_atlas_{lab}"] = o[1]
    Hw = warp(H, ah, A, t, c, asx, ashape)
    # resample floor: DBT's own FLAIR-space native mask through the same flair.tfm vs its atlas mask
    do_floor = (int(re.search(r"\d+", p)[0]) + int(re.search(r"week-(\d+)", v)[1])) % 4 == 0   # ~1/4 of visits
    if do_floor:
        Df, adf = rd(b + "DeepBraTumIA-segmentation/native/segmentation/flair_seg_mask.nii.gz")
        Dw = warp(Df, adf, A, t, c, asx, ashape)
    else: Dw = S
    for lab in (1, 2):
        idx = np.argwhere(Hw == lab); o = octants({"x": idx}, ashape)["x"]
        r[f"oct_hdg_atlas_{lab}"] = o[0].tolist()
        r[f"n_hdg_atlas_{lab}"] = int((Hw == lab).sum())
    # outside (HDG foreground not landing in atlas field)
    r["hdg_native_vox_total"] = int((H > 0).sum()); r["hdg_atlas_vox_total"] = int((Hw > 0).sum())
    # floors/diagnostics
    r["dice_atlas_dbt_vs_hdg_whole"] = float(2 * ((S > 0) & (Hw > 0)).sum() / max(1, (S > 0).sum() + (Hw > 0).sum()))
    r["dice_atlas_dbt_vs_hdg_enh"] = float(2 * ((S == 1) & (Hw == 2)).sum() / max(1, (S == 1).sum() + (Hw == 2).sum())) if ((S == 1).sum() + (Hw == 2).sum()) else float("nan")
    r["dice_resample_floor_whole"] = float("nan") if not do_floor else float(2 * ((S > 0) & (Dw > 0)).sum() / max(1, (S > 0).sum() + (Dw > 0).sum()))
    r["n_dbt_warped_whole"] = int((Dw > 0).sum()); r["n_dbt_atlas_whole"] = int((S > 0).sum())
    # label cross-tab on atlas grid (rows hdg 0..2, cols dbt 0..3)
    ct = np.zeros((3, 4), np.int64)
    for hl in range(3):
        for dl in range(4):
            ct[hl, dl] = int(((Hw == hl) & (S == dl)).sum()) if (hl or dl) else 0
    r["crosstab_hdg_rows_dbt_cols"] = ct.tolist()
    r["atlas_json_mm3"] = json.loads(Z().read(b + "DeepBraTumIA-segmentation/atlas/segmentation/measured_volumes_in_mm3.json"))
    return r

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scratch", required=True)
    ap.add_argument("--max-patients", type=int, default=0); ap.add_argument("--procs", type=int, default=7)
    a = ap.parse_args()
    names = zipfile.ZipFile(ZIP).namelist(); visits = collections.defaultdict(list)
    for n in names:
        m = re.match(r"Imaging/(Patient-\d+)/(week-\d+(?:-\d+)?)/$", n)
        if m: visits[m[1]].append(m[2])
    pats = sorted(visits)[: a.max_patients or None]
    jobs = [(p, v) for p in pats for v in sorted(visits[p])]
    with Pool(a.procs, initializer=_init) as pool: rows = pool.map(one_visit, jobs, chunksize=2)
    json.dump(rows, open(f"{a.scratch}/visits_raw.json", "w"))
    print("visits", len(rows), "missing", sum(1 for r in rows if r["missing"]))
if __name__ == "__main__": main()
