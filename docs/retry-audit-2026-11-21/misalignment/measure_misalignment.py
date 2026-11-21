"""Estimate residual misalignment between DeepBraTumIA atlas-space masks and the
project's LUMIERE pipeline images (CPU-light; sampled visits only).

Study mapping (src/preprocessing/geometry.py align_masks): nibabel resample_from_to,
order=0, atlas seg_mask -> pre-resize CT1 grid (_tmp/CT1_bet.nii.gz affine), affines only.
Here the atlas-space CT1 skull-strip image that DBT drew the mask on is rigidly registered
(Mattes MI) to the pipeline CT1_bet; the residual transform corrects the mask.

Usage: python -I measure_misalignment.py --out SCRATCH_DIR [--n 25] [--seed 0] [--smoke 2]
Needs SimpleITK (installed to a scratch --target dir, pass via PYTHONPATH), nibabel, scipy, matplotlib.
"""
import argparse, io, json, random, sys, time, zipfile
from pathlib import Path
import numpy as np, nibabel as nib
import SimpleITK as sitk
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

REPO = Path("/home/adithya/projects/world-model")
PRE = REPO / "data/lumiere_preprocessed"
ZIP = REPO / "data/lumiere/LUMIERE_Imaging.zip"
DBT = "DeepBraTumIA-segmentation/atlas"


def to_sitk(img):
    """nibabel image (RAS affine) -> SimpleITK image (LPS physical)."""
    a = img.affine.astype(float); d = np.asarray(img.dataobj, dtype=np.float32)
    sp = np.linalg.norm(a[:3, :3], axis=0); R = a[:3, :3] / sp
    L = np.diag([-1, -1, 1.0]); R = L @ R; o = L @ a[:3, 3]
    s = sitk.GetImageFromArray(np.ascontiguousarray(d.transpose(2, 1, 0)))
    s.SetSpacing(sp.tolist()); s.SetOrigin(o.tolist()); s.SetDirection(R.flatten().tolist())
    return s


def ras(p):  # LPS point -> RAS
    return np.array([-p[0], -p[1], p[2]])


def register(fixed, moving, seed=0):
    """Transform T maps fixed-space points to moving-space points (ITK convention)."""
    fmask = sitk.Cast(fixed > 0, sitk.sitkUInt8)
    arr = sitk.GetArrayFromImage(fmask); idx = np.argwhere(arr)
    ctr = fixed.TransformContinuousIndexToPhysicalPoint(idx.mean(0)[::-1].tolist())
    tx = sitk.Euler3DTransform(); tx.SetCenter(ctr)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(32)
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, seed)
    R.SetMetricFixedMask(fmask)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(2.0, 1e-4, 200, relaxationFactor=0.5)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx, inPlace=True)
    R.Execute(fixed, moving)
    return tx, R.GetMetricValue()


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def surface(m):
    return m & ~ndi.binary_erosion(m)


def measure(patient, visit, zf, scratch, overlay=False):
    vdir = PRE / patient / visit / "_tmp"
    fixed_nib = nib.load(str(vdir / "CT1_bet.nii.gz"))
    prefix = f"Imaging/{patient}/{visit}/{DBT}"
    seg_nib = nib.Nifti1Image.from_bytes(zf.read(f"{prefix}/segmentation/seg_mask.nii.gz") if False else
                                         __import__("gzip").decompress(zf.read(f"{prefix}/segmentation/seg_mask.nii.gz")))
    mov_nib = nib.Nifti1Image.from_bytes(__import__("gzip").decompress(zf.read(f"{prefix}/skull_strip/ct1_skull_strip.nii.gz")))
    seg = np.asarray(seg_nib.dataobj)
    union = nib.Nifti1Image((seg > 0).astype(np.uint8), seg_nib.affine)
    # study mapping
    study = np.asarray(resample_from_to(union, (fixed_nib.shape, fixed_nib.affine), order=0).dataobj) > 0
    fixed = to_sitk(fixed_nib); moving = to_sitk(mov_nib)
    fixed_n = sitk.Normalize(fixed); moving_n = moving
    t0 = time.time()
    tx, metric = register(fixed, moving)
    # corrected mask: for fixed voxel x, sample atlas mask at T(x)
    segs = to_sitk(nib.Nifti1Image((seg > 0).astype(np.uint8), seg_nib.affine))
    corr_s = sitk.Resample(segs, fixed, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    corr = sitk.GetArrayFromImage(corr_s).transpose(2, 1, 0) > 0
    # baseline resample sanity (identity transform via sitk) vs nibabel
    ident = sitk.GetArrayFromImage(sitk.Resample(segs, fixed, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)).transpose(2, 1, 0) > 0
    brain = np.asarray(fixed_nib.dataobj) != 0
    # displacement of mask: corrected location of a mask point q is Tinv(q)
    inv = tx.GetInverse()
    ii = np.argwhere(study)
    out = {"patient": patient, "visit": visit, "mask_vox": int(study.sum()), "corr_vox": int(corr.sum()),
           "metric": metric, "secs": round(time.time() - t0, 1),
           "atlas_shape": list(seg_nib.shape), "pre_shape": list(fixed_nib.shape),
           "nib_vs_sitk_identity_dice": dice(study, ident)}
    if len(ii) == 0:
        return out, None
    P = np.array([fixed.TransformContinuousIndexToPhysicalPoint((float(k), float(j), float(i))) for i, j, k in
                  ii[:, [0, 1, 2]][:, ::-1][:, ::-1]]) if False else None
    # physical coords via affine (RAS) then LPS
    ras_pts = nib.affines.apply_affine(fixed_nib.affine, ii)
    lps_pts = ras_pts * np.array([-1, -1, 1.0])
    moved = np.array([inv.TransformPoint(p.tolist()) for p in lps_pts])
    disp = (moved - lps_pts) * np.array([-1, -1, 1.0])  # RAS mm
    sidx = np.argwhere(surface(study))
    sp = nib.affines.apply_affine(fixed_nib.affine, sidx) * np.array([-1, -1, 1.0])
    sd = (np.array([inv.TransformPoint(p.tolist()) for p in sp]) - sp) * np.array([-1, -1, 1.0])
    cen = disp.mean(0)
    params = tx.GetParameters()  # rx, ry, rz (rad), tx,ty,tz (mm) in LPS, about center
    angle = float(np.degrees(np.sqrt(sum(p * p for p in params[:3]))))
    # transform at brain centre of rotation -> translation of Tinv about center
    ctr = np.array(tx.GetCenter())
    t_ctr = (np.array(inv.TransformPoint(ctr.tolist())) - ctr) * np.array([-1, -1, 1.0])
    out.update({
        "rot_deg": angle, "trans_at_center_mm": float(np.linalg.norm(t_ctr)),
        "trans_at_center_ras_mm": [float(x) for x in t_ctr],
        "centroid_shift_mm": float(np.linalg.norm(cen)),
        "centroid_shift_ras_mm": [float(x) for x in cen],
        "mean_surface_disp_mm": float(np.linalg.norm(sd, axis=1).mean()),
        "dice_study_vs_corrected": dice(study, corr),
        "outside_brain_frac_study": float((~brain[study]).mean()),
        "outside_brain_frac_corrected": float((~brain[corr]).mean()) if corr.any() else float("nan"),
        "brain_vox": int(brain.sum()),
    })
    ov = None
    if overlay:
        ov = (np.asarray(fixed_nib.dataobj), study, corr, ii.mean(0))
    return out, ov


def save_overlay(path, ov, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    img, a, b, c = ov; c = np.round(c).astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    for k, (name, sl) in enumerate([("sag", lambda m: m[c[0]].T), ("cor", lambda m: m[:, c[1]].T), ("ax", lambda m: m[:, :, c[2]].T)]):
        ax[k].imshow(sl(img), cmap="gray", origin="lower")
        for m, col in ((a, "red"), (b, "cyan")):
            s = sl(m.astype(float))
            if s.any(): ax[k].contour(s, levels=[0.5], colors=col, linewidths=1)
        ax[k].set_title(name); ax[k].axis("off")
    fig.suptitle(title + "  red=study-mapped  cyan=registration-corrected"); fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--overlays", type=int, default=4)
    ap.add_argument("--only", default="", help="comma list of sample indices to run (re-run subset, e.g. for overlays)")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(ZIP)
    names = set(zf.namelist())
    ext = REPO / "data/autoseg/extracted/Imaging"
    cands = {}
    for pdir in sorted(PRE.iterdir()):
        for vdir in sorted(pdir.iterdir()):
            f = vdir / "_tmp/CT1_bet.nii.gz"; m = ext / pdir.name / vdir.name / DBT / "segmentation/seg_mask.nii.gz"
            if f.exists() and m.exists() and f"Imaging/{pdir.name}/{vdir.name}/{DBT}/skull_strip/ct1_skull_strip.nii.gz" in names:
                if np.asarray(nib.load(str(m)).dataobj).any():
                    cands.setdefault(pdir.name, []).append(vdir.name)
    rng = random.Random(a.seed)
    pats = sorted(cands); rng.shuffle(pats)
    sel = []
    rounds = 0
    while len(sel) < a.n and rounds < 5:
        for p in pats:
            vs = [v for v in cands[p] if (p, v) not in sel]
            if vs and len(sel) < a.n: sel.append((p, rng.choice(vs)))
        rounds += 1
    if a.smoke: sel = sel[:a.smoke]
    only = [int(x) for x in a.only.split(",") if x]
    rows = []
    for i, (p, v) in enumerate(sel):
        if only and i not in only: continue
        try:
            r, ov = measure(p, v, zf, out, overlay=(i in only) if only else i < a.overlays)
        except Exception as e:
            r, ov = {"patient": p, "visit": v, "error": repr(e)}, None
        rows.append(r); print(i, r.get("secs"), r.get("rot_deg"), r.get("centroid_shift_mm"), r.get("dice_study_vs_corrected"), r.get("error", ""), flush=True)
        if ov is not None: save_overlay(out / f"overlay_{i:02d}.png", ov, f"case{i}")
        (out / ("per_visit_subset.json" if only else "per_visit.json")).write_text(json.dumps(rows, indent=1))

if __name__ == "__main__":
    main()
